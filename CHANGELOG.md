# Changelog

## [Unreleased]

Commits after the 0.5.2 release commit (`620d9a77e`).

### Added

- **`fsci-stats`:** `MultivariateT` accepts positive infinite degrees of freedom
  as the Gaussian limit, including CDFs, rectangle probabilities, scalar and
  batch densities, covariance, entropy, marginals, and random sampling. Gaussian
  diagonal probabilities reduce to independent univariate masses; correlated
  probabilities retain the integration budget and convergence diagnostics.
- **`fsci-stats`:** `MultivariateT::cdf` and `cdf_between`, with numerical
  integration of conditional Student-t probabilities, exact univariate marginal
  reduction, reproducible integration seeds, and `_with_options` variants exposing
  evaluation budgets, error estimates, and convergence status
  ([#21](https://github.com/Dicklesworthstone/frankenscipy/issues/21)).
- **`fsci-sparse`:** `minres_with_options` with `MinresOptions`: shifted
  `(A - shift I)` solves, SPD inverse preconditioners and warm starts for
  sparse and matrix-free operators, with the true residual checked
  (`ceb1483c6`, `71411a43f`).
- **`fsci-stats`:** `GenHalfLogistic::try_fit`, maximum likelihood with
  location 0 and scale 1, including the attained c = 1 endpoint
  (`fa0fe4c2a`).

### Fixed

- **`fsci-stats`:** Multivariate Student-t densities retain their Gaussian limit
  for large finite degrees of freedom through a gamma-recurrence normalizer and
  a cancellation-free radial kernel. Scaled Mahalanobis calculations preserve
  finite log densities when squared distances overflow or underflow, including
  subnormal positive degrees of freedom. Scalar and batch paths share the same
  arithmetic, and infinite observations have zero density.
- **`fsci-stats`:** `MultivariateT` validates every shape row before symmetry
  indexing, returning an error for ragged matrices instead of panicking, and
  rejects non-finite location and shape parameters.
- **`fsci-stats`:** Bradford is fitted by positive-shape maximum likelihood
  instead of a moment surrogate (`fa0fe4c2a`).
- **`fsci-opt`:** CASP minimization keeps one objective-evaluation budget
  across landscape probing, primary solves, Newton refinement and the
  Hardened fallback. It reports exact evaluation counts, returns an evaluated
  finite point when the budget runs out, and never restarts after a callback
  or budget stop (`90186824c`).

### Changed

- **`fsci-sparse`:** `minres` checks every operator product for finite values
  and verifies the true residual before it returns. Its updates use plain f64
  arithmetic wherever that gives the same bits as the exponent-retaining path
  (`452348383`). On a 5-point Laplacian with no preconditioner, a solve takes
  about 1.3 times as long as in 0.5.2, with the same iteration count.

### Maintenance

- `rustfmt` applied to the new fit files (`ecc6c5533`), and two clippy fixes
  in the new MINRES and CASP tests (`22df5fc1c`).

## [0.5.2] — 2026-11-29

### Changed

- **`fsci-stats` results that now match SciPy (`70982bdf0`):**
  - `power_divergence` and `chisquare` evaluate SciPy's expression for every
    term, with no zero guard, so zero observed or expected counts give SciPy's
    `inf` or `NaN` instead of a finite statistic. `chisquare([1, 1], [2, 0])`
    was `(0.5, 0.4795)` and is now `(inf, 0)`, as in SciPy. An infinite
    statistic has p-value 0 and a `NaN` statistic has p-value `NaN`. Positive
    counts give the same bits as before.
  - `mod_log_likelihood_test` uses lambda = -1, SciPy's
    `"mod-log-likelihood"`. It used lambda = 2/3, which is `"cressie-read"`.
- **`MatrixNormal` and `MatrixT` refuse singular factors (`fsci-stats`,
  `472fbde68`):** a singular row or column covariance was accepted and gave a
  `-inf` log-determinant and wrong densities. Their `from_covariance`
  constructors, and those of `MultivariateNormal`, `MultivariateT`, `Wishart`
  and `InvWishart`, now share one check: a carried Cholesky factor is accepted
  when every diagonal entry is finite and strictly positive, at any scale.
  Before, those four refused a factor whose diagonal fell at or below 1e-15,
  so `Covariance::from_diagonal(&[1e-40])` was rejected. This is part of
  [#3](https://github.com/Dicklesworthstone/frankenscipy/issues/3).
- **The existing permutation tests follow `scipy.stats.permutation_test`
  (`fsci-stats`, `7f448658d`, `6e09eee59`):** `permutation_test`,
  `permutation_test_with_options` and `PermutationMethod::test` now run on the
  new permutation engine (see Added), so their p-values change.
  - When there are at most `n_permutations` distinct partitions, every one is
    enumerated and the p-value is count / N. Otherwise the random partitions
    come from a different seeded generator than in 0.5.1.
  - The p-value is twice the smaller inclusive tail, with SciPy's tie
    tolerance of 100 machine epsilons relative to the observed statistic. In
    0.5.1 it was the share of draws with `|T| >= |T_obs|`, so adding a
    constant to the statistic changed it.
  - Each sample needs at least two observations, all finite, and the
    statistic must be finite on every resample. Otherwise `permutation_test`
    returns `(NaN, NaN)`, as it did for empty or `NaN` samples, and the other
    two return an error. `permutation_test_with_options` checks this after
    Hardened mode's non-finite projection, when that is allowed.
  - In Hardened mode each sample is checked against
    `hardened_max_pairwise_len` and `hardened_max_sample_len`, as in
    `ttest_ind_with_options`, `pearsonr_with_options` and
    `spearmanr_with_options`. The work is bounded by `hardened_max_resamples`:
    at most `n_resamples` statistic calls, and an exact enumeration only when
    its count is at most `n_resamples`.
- **`monte_carlo_test` and `MonteCarloMethod::test` use the same tails
  (`fsci-stats`, `7f448658d`):** a two-sided p-value is twice the smaller
  tail instead of the share of draws with `|T| >= |T_obs|`, and both one-sided
  tails use the tie tolerance. The sampler and seed stream are unchanged.
  `goodness_of_fit` uses one-sided tails, so only the tolerance reaches it.
- **`dbode` returns frequencies in physical units, `w / dt` (`fsci-signal`,
  `5463457fa`).** `dfreqresp` keeps radians per sample.

### Added

- **`fsci-stats`:**
  - Exact and paired permutation inference: independent samples, paired
    labels and sign flips, and within-sample pairings, with exact null
    distributions when the number of distinct arrangements fits the resample
    budget (`7f448658d`).
  - Continuous distributions built from user-defined densities (`804188960`).
  - Stable modes for fourteen continuous families that returned `NaN`
    (`3ca46b96d`).
  - Noncentral chi-squared maximum-likelihood fitting and stable densities
    (`2f00698fb`), and standardized Student t fitting by profiled maximum
    likelihood (`260bb49df`).
- **`fsci-opt`:**
  - Constrained simplicial SHGO with bounded refinement (`75cf5cb90`).
  - Global MILP bounds and configurable optimality gaps (`66d59a2ee`).
  - Callable robust losses across nonlinear least squares (`aa3b4ecd3`).
  - Missing observations in weighted `curve_fit`: `CurveFitNanPolicy`
    (`Raise`, `Omit`) and SciPy's `check_finite` defaults (`e94b5a4a5`).
  - Rectangular assignments with forbidden edges and maximization
    (`5e46d4c04`).
- **`fsci-integrate`:**
  - Complex adaptive quadrature with component diagnostics (`b21306a3e`).
  - Stiff solvers for complex ODEs (`ccbd33069`).
  - ODEPACK controls for `odeint`: scalar or componentwise tolerances, first
    and maximum steps, the per-output step budget, and analytic or banded
    Jacobians (`7882b25b5`).
  - Known interior features in adaptive vector quadrature (`e075bde46`).
  - `nsum` over left-infinite and bilateral series (`956094809`).
  - Reproducible randomized QMC with valid uncertainty estimates
    (`8bc1a2f33`).
  - Analytic sparse Jacobians in CASP stiffness selection (`7daea6db8`).
- **`fsci-linalg`:** complex triangular solves with transpose, adjoint and
  matrix right-hand sides (`ac45a697d`), and complex factorizations shared
  across matrix right-hand sides (`67478ea58`).
- **`fsci-sparse`:** `cg_preconditioned` for caller-supplied inverse
  preconditioners (`8270fc5a7`), and `lsqr_with_options` with SciPy's controls,
  stop codes and diagnostics (`da9bd4493`).
- **`fsci-signal`:**
  - Paired STFT analysis and least-squares reconstruction (`443d47051`).
  - `sosfilt_with_state` and a prepared `SosFilter` for resumable block
    filtering (`14d353ca6`).
  - Gustafsson zero-phase filtering on short records (`21c2970bf`).
  - Pole placement for multi-input systems, real and complex (`11573d088`).
- **`fsci-ndimage`:** `rotate` for arrays of rank 2 and up, and `rotate_axes`,
  with SciPy's spline boundaries (`48ab4f467`).
- **`fsci-interpolate`:** `LinearNDInterpolator` in three through seven
  dimensions, locating queries with the tolerances SciPy's
  `LinearNDInterpolator` uses (`0a7f80a66`, `17897ba5f`).
- **`fsci-spatial`:** `Delaunay::find_simplex_with_eps`, which takes SciPy's
  two point-location tolerances separately (`17897ba5f`).

### Fixed

- **`fsci-stats`:**
  - `Kstwo::var` (`bc531625d`, `8418f3ab9`, `cda7b7ac1`): the nearest f64 to
    the exact value at n = 1 and 2, and at least as close to exact as 0.5.1 at
    every n with an exact reference (n = 1 to 21, 50 and 100). In paired
    timings it is never slower than 0.5.1's `var`. `Kstwo::mean` is
    bit-identical.
  - `VonMisesFisher` sampling
    ([#4](https://github.com/Dicklesworthstone/frankenscipy/issues/4),
    `c22bf444c`): a mean within the unit-norm tolerance but not exactly unit
    no longer sends every sample to the antipode, concentrated samples no
    longer collapse onto the mean at p = 3, and p >= 4 at kappa > 1e6 is
    sampled instead of refused.
  - Covariance decompositions, singular spectral geometry and finite
    covariance transforms after intermediate overflow (`c66afddfe`,
    `6a35a4daf`).
  - Maximum-likelihood fits: Cauchy (`c8774bd80`), ExponNorm (`09c8ca901`),
    standardized shapes (`d36b3f878`), generalized normal (`155798343`),
    skew-normal and integer Erlang (`677ef8e8b`), generalized gamma in both
    shape regions (`f5eb014f7`), and Normal across extreme measurement scales
    (`b2c67a628`). Public numerical distribution fitting is restored
    (`1abeafb9d`).
- **`fsci-opt`:**
  - Least squares: minimum-norm steps in rank-deficient TRF models
    (`70aec5299`), TRF descent normalized before LSMR regularization
    (`f2545c6b0`), exact trust-region steps across residual scales
    (`b45cc71e7`), finite Jacobian scaling (`0cc71d956`), finite costs and
    scaled covariance (`5a2eb3551`), finite custom-loss curvature after
    cancellation (`20fdfd5ef`), and derivatives at representable nodes within
    bounds (`5c7899f39`).
  - Root finding: DF-SANE no longer reports false convergence or accepts
    invalid trials (`67351c891`); hybrid roots across equation scales
    (`cb3152725`), including from a singular start, where a failed Newton step
    from a freshly differenced Jacobian now falls back to the damped step
    (`e958b85e5`); Newton steps in nearly dependent equations (`52f0a6f06`)
    and backtracking from overflowing trials (`fb2e91b17`); exact LM roots at
    both ends of the iteration budget (`1f20a26d4`); scaled QR for rectangular
    LM root fits (`c11c2951f`); Newton-Krylov memory bounded with restarted
    GMRES (`77751df0d`); derivative-free secant solvers (`7309d051f`).
  - Brent minimization keeps downhill bracket samples (`71393a181`) and
    expands scalar seed intervals, reporting bracket failures (`e24343e9b`).
  - Bounded TNC keeps gradients and Newton steps feasible (`bc47bbb5f`),
    numerical derivatives respect representable stencils (`30bde6d70`), and
    weighted isotonic pooling is range safe (`c157db2cb`).
- **`fsci-integrate`:**
  - Quadrature: the final Richardson trapezoid panel (`497e5a0a6`), errors
    from every nested level (`a5785c840`), both unresolved tanh-sinh tails
    (`6adb87144`), scaled vector quadrature and cancellation (`734b35696`),
    shifted tail weights and bilateral addition error (`265db2378`), low-order
    `nsum` terms and quadrature error (`6520037a9`), overflow in
    infinite-series corrections (`9be681e90`), and cubature domains,
    singularity breakpoints and accuracy at extreme ranges (`74dcb5d85`,
    `1fbdf4e30`).
  - ODEs: LSODA refuses nonfinite derivatives (`86bd30372`), terminal event
    roots are refined to SciPy's precision (`841813eba`), and CASP stiffness
    probes keep finite-difference evidence and two-step spectral gains
    (`10a2f50f5`, `5d3ce50c3`).
  - BVP parameter Jacobians and convergence certification (`ba3589c4f`).
- **`fsci-linalg`:** `expm` scaling when finite column norms overflow, real
  and complex (`ec936330f`); banded Cholesky accepts small nonzero pivots and
  refuses nonfinite input (`2b80a1fba`); the requested transposed band system
  is solved and certified (`ecff2741e`); the stabilizing continuous and
  discrete Riccati solutions (`5e7ecf70d`, `be80ba7c5`); complex quotients
  across the binary64 exponent range (`0651909d6`); complex structured
  systems use the selected triangle (`77fe3bf73`) and report structured
  conditioning (`f77ac3bc6`); Jordan terms and scaled matrix functions
  (`57351e0ab`).
- **`fsci-sparse`:** DIA storage width through products, `nnz` and NPZ I/O
  (`7ffe8de44`); random sampling terminates for every seed, and tall COO and
  CSC results stay sparse (`ab721807c`); SciPy's diagonal broadcasting,
  lengths and inferred shape (`4a6632d72`); triangular solves with duplicate
  entries and batched right-hand sides (`4ca8cca1c`); GMRES stops and detects
  breakdown on the actual residual (`1cab14415`); BiCGSTAB convergence is
  checked against the returned iterate (`cd5211693`); Arnoldi keeps
  resolvable directions (`c34a76d62`); `svds` keeps singular triplets accurate
  across extreme matrix scales by normalizing products before forming the Gram
  operator, and refuses incomplete, non-finite or information-losing products
  (`60b91bf1a`). The added scaling and checks cost about 2-3% on the bundled
  `perf_svds` benchmark.
- **`fsci-spatial`:** `Delaunay::find_simplex` no longer loses a point on the
  hull to rounding in an ill-conditioned simplex. Where the walk would leave
  through a hull facet by less than `sqrt(tol)`, the brute-force scan decides,
  and it still refuses points outside by more than `tol` (`17897ba5f`).
- **`fsci-signal`:** `freqz`, `freqs`, ZPK and SOS responses detect poles by
  exact zero and divide without leaving the f64 range, and long filters are no
  longer truncated by the FFT shortcut (`5463457fa`); STFT normalization,
  windows, boundary extension, padding and frame times (`443d47051`);
  decimation through pole-preserving SOS filters (`ba691b41a`).
- **`fsci-ndimage`:** 2-D `fourier_ellipsoid` uses the disk Bessel kernel
  (`1753239d4`).

### Maintenance

- Both lock files refreshed to the latest semver-compatible releases
  (`a5967a55a`), and `rustfmt` applied to the 22 files that had drifted
  (`d12ed3b30`).
- Two tests corrected. GMRES's non-finite-operator test now expects the
  `NonFiniteInput` error that `1cab14415` introduced (`90259da14`). The live
  `place_poles` comparison checks fsci against the requested poles for the two
  generated plants where SciPy's own YT method does not converge, and against
  SciPy everywhere else (`2573856ba`).

### Known limits

- **COBYLA (carried forward from 0.4.0):** fsci follows OpenBLAS's SkylakeX
  evaluation order. On hosts where NumPy and SciPy use other kernels (Haswell,
  Zen and older), borderline problems can end with a different status. For
  example, in hs7 fsci stops `Infeasible` at maxcv 4e-8 against catol 1.49e-8,
  while SciPy on Haswell kernels reports success
  ([#17](https://github.com/Dicklesworthstone/frankenscipy/issues/17)).
- **Still open:**
  full scale and decomposition parity for `Covariance`
  ([#3](https://github.com/Dicklesworthstone/frankenscipy/issues/3));
  the `sha2` 0.11 formatting migration for the optional perf and ELF probes
  ([#9](https://github.com/Dicklesworthstone/frankenscipy/issues/9));
  exact or integer entry points for `chisquare` and Benford
  ([#16](https://github.com/Dicklesworthstone/frankenscipy/issues/16)).
- **Closed since 0.5.1:** the 0.5.1 notes listed these as open.
  [#4](https://github.com/Dicklesworthstone/frankenscipy/issues/4) is fixed
  above.
  [#2](https://github.com/Dicklesworthstone/frankenscipy/issues/2) (N-D
  geometry is bounded before allocation) and
  [#6](https://github.com/Dicklesworthstone/frankenscipy/issues/6)
  (header-only MAT allocations are bounded) were already fixed in 0.3.0
  (`9f845e734`), and
  [#18](https://github.com/Dicklesworthstone/frankenscipy/issues/18)
  (`diff_sparse_lobpcg`) in 0.4.0 (`1e49e045c`).
  [#15](https://github.com/Dicklesworthstone/frankenscipy/issues/15): the
  Tokio edge in `Cargo.lock` is declared only under
  `cfg(all(target_os = "emscripten", wasm_bindgen_unstable_tokio))`, an
  unsupported opt-in build. `cargo tree -i tokio` is empty for the host,
  `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`,
  `wasm32-unknown-unknown` and `wasm32-unknown-emscripten`; the contributor
  rules now check the ban per supported target (`ea1e8a93b`).

## [0.5.1] — 2026-11-23

Supersedes the unpublished `v0.5.0` source tag (`95af13267`) as the live
crates.io and GitHub Release for all 19 `fsci-*` crates.

### Fixed

- **Constrained differential evolution (`fsci-opt`, `3ef449521`):**
  - Check constraint feasibility before evaluating differential-evolution
    objectives and count actual objective calls including non-finite feasible
    results.
  - Replace the range-based stopping shortcut with a scaled population standard
    deviation and an explicit validated absolute tolerance.
- **Generalized Pareto MLE and tail stability (`fsci-stats`, `b33628b19`):**
  - Replace the shape moment estimate with constrained fixed-location/scale MLE,
    including explicit handling for unbounded or unidentifiable likelihoods.
  - Correct finite-support density and survival endpoints, and evaluate CDF,
    log probabilities, and inverse tails without small-shape cancellation or
    avoidable product overflow.
- **Narrow interval-censored likelihoods (`fsci-stats`, `1df61a5ea`):**
  - Recover narrow interval mass with bounded, error-checked log-scaled density
    quadrature when endpoint tail logarithms lose separation, preserve support
    checks, reject invalid probability models, and factor the positive digamma
    score solver for gamma-family fits.
- **Workspace release-gate tests (`12a2c0a51`):**
  - Import `rand::RngExt` in `diff_stats_genpareto.rs` for `rand 0.10.4`
    compatibility under `-D warnings`.
  - Serialize the 256×128 tall / 128×256 wide `pinv` certificate test in
    `fsci-linalg` against `toggle_ab_pinv_cholesky::LOCK` so parallel test
    threads do not race on global toggle hit counters.

## [0.5.0] — 2026-11-22

### Added

- **Sparse and matrix-free least squares in `fsci-opt`:**
  - TRF and Dogbox accept analytic CSR Jacobians through
    `LeastSquaresJacobian::new_sparse`, matrix-free Jacobian operators, and
    numerical dependency patterns through `JacobianSparsity::from_rows` or
    `from_csr`, with grouped two-point and three-point finite differences and
    bound-aware one-sided stencils.
  - Sparse Jacobians stay compressed through robust losses, parameter scaling,
    active-variable selection, and LSMR trust-region subproblems, and integrate
    with weighted `curve_fit` and bounded linear least squares
    (`lsq_linear_with_options`, CSR or matrix-free LSMR).
  - Least-squares iteration callbacks and cancellation support; bounded Dogbox
    solver; parameter scales and dense analytic Jacobians across TRF, Dogbox,
    and LM.
- **Global & mixed-integer optimization in `fsci-opt`:**
  - Mixed-integer differential evolution (`dbaf8d792`), semi-continuous and
    semi-integer MILP variable domains (`ed68fc5b4`), and LP equilibration
    preserving user units (`ba8c9c50d`).
- **Sparse & banded ODE/IVP and quadrature in `fsci-integrate`:**
  - Analytic and sparse Jacobians with sparse Newton factorizations in BDF and
    Radau (`2564a5739`, `829f32298`, `615ac6afb`), compact banded Jacobians
    and pivoted solves in LSODA (`f0ebdb34a`), and sparse-structure CASP
    diagnostics (`86dcd5af8`).
  - Callable `nquad` integration ranges and per-variable options (`084fef5c0`),
    plus endpoint event ordering and dense-output event coverage.
- **Expanded statistical estimation and UNU.RAN sampling in `fsci-stats`:**
  - Maximum-likelihood fitting across continuous location-scale families,
    censored observations (`f670fc661`), truncated normal / Weibull / Pareto
    families, heavy-tailed and bounded-support families (Landau, trapezoid,
    Rice, normal inverse Gaussian, beta-prime, logistic, ExponWeibull profile
    MLE, Mielke profile MLE, Gompertz, generalized logistic, fixed-scale
    Nakagami), and discrete families (`LogSeries`, `RandInt`, `Zipfian`, plus
    `NchypergeomWallenius::try_fit_odds` for known urn dimensions; resolves
    [#14](https://github.com/Dicklesworthstone/frankenscipy/issues/14)).
  - UNU.RAN-style numerical inversion and ratio-of-uniforms samplers:
    `FastGeneratorInversion`, `NumericalInversePolynomial`, and
    `SimpleRatioUniforms`.
- **Sparse linear algebra, ODR, and I/O:**
  - `fsci-sparse`: SciPy LSMR controls and diagnostics (`1181cd6fc`), refined
    `svds` smallest singular triplets (`7726a7e77`, `f194f4dc5`), 1-norm
    condition estimate and transpose SPLU solve (`7034edf0d`), and stable
    sparse grouping in COO addition (`bc756c5fb`).
  - `fsci-odr`: implicit model fitting with constrained continuation
    (`182d896b5`) and mixed-magnitude scaling preserving covariance units.
  - `fsci-io`: NetCDF unlimited record variable read/write (`4c341fcb1`).
  - `fsci-runtime`: opt-in `bench-harness` feature and recalibrated CASP solver
    loss matrix with refreshed RaptorQ sidecar and decode proof.

### Changed (breaking)

- `LeastSquaresResult::jac` now holds `LeastSquaresMatrix::Dense` or `Sparse`.
  Use `as_dense()` / `as_sparse()` to borrow the stored representation or
  `to_dense()` to allocate a dense copy.
- `LeastSquaresOptions` adds `jac_sparsity`; `tr_solver` now defaults to
  `TrustRegionSolver::Auto`. Dense inputs retain the previous Exact route.
  Explicit Exact and LM reject sparse Jacobians; LM also rejects numerical
  sparsity patterns. Struct literals can use `..Default::default()`.

### Fixed

- **Build, test, formatting, Clippy, and integrity gates ([#20](https://github.com/Dicklesworthstone/frankenscipy/issues/20)):**
  - Fixed the five-family oracle comparator unit test in `fsci-conformance` and
    aligned `diff_io_loadmat_corpus` (`ArffAttribute::name()`) and
    `diff_stats_mstats_trimmed_mean` (`FastGeneratorInversion`,
    `NumericalInversePolynomial`, `SimpleRatioUniforms`) with current crate APIs.
  - Updated `FDistribution::logpdf_many` / `pdf_many` to match the log-space
    `logpdf` / `pdf` formulation byte-for-byte, raised `kstwo_raw_moments_12`
    global panel limit after `quad_vec`'s global-panel enforcement, added
    tail-scaled interval refinement in `NumericalInverseHermite` with SciPy's
    combined `min(abs, rel)` `x_error` metric in `FastGeneratorInversion::evaluate_error`,
    and aligned stale `fsci-stats` (`Fisk`/`InverseGamma`/`InvWeibull` MLE,
    `TruncWeibullMin` closed `[a, b]` support) and `fsci-integrate` Radau
    sparse CSC LU unit/integration assertions with current SciPy 1.17.1 parity.
  - Added SciPy 1.17.1's unit-zoom early exit (`gh-20999`) to
    `fsci_ndimage::zoom` and aligned `fsci-ndimage` order-3 `Reflect` identity
    metamorphic assertions with SciPy 1.17.1's `_init_causal_reflect` boundary
    contract (`c2e093d0c`), while preserving exact `1e-12` identity checks for
    `Mirror` (orders 0/1/3) and `Reflect` (orders 0/1).
  - Updated `fsci-runtime` `calibrated_ranking_holds` for the recalibrated
    `DiagonalFastPath` near-singular failure mass, aligned the
    `FSCI-P2C-013` `ivp_solve_linear_growth_terminal_event` fixture and
    `scipy_integrate_oracle.py` with `fd907a7d9` and SciPy 1.17.1's exact
    terminal-event `t_eval` cutoff, refreshed the
    `artifacts/casp-calibration-solver.json` RaptorQ sidecar, anchored
    `diff_integrate_solve_ivp_dense_events.rs` in `tolerance_baseline.json`,
    annotated all `status_literal_guard.py` convergence literals, updated
    `README.md` fact counts, and cleared all `rustfmt` and `-D warnings` Clippy
    lints across all 19 crates.
- **High-concurrency `fsci-sparse` test deadlock ([#19](https://github.com/Dicklesworthstone/frankenscipy/issues/19)):**
  - Removed the separate `BANDED_TOGGLE_LOCK` mutex and unified
    `RestoreBandedToggle` under `PERF_TOGGLE_TEST_LOCK` (snapshotting and
    restoring `SPLU_BANDED_ENABLE` strictly inside the lock), eliminating the
    AB/BA lock-order inversion at `--test-threads=32`.
- **Minimizer audit fingerprints ([#5](https://github.com/Dicklesworthstone/frankenscipy/issues/5)):**
  - `feed_minimize_options` now hashes every field of `MinimizeMethodOptions`
    with explicit option-presence flags, IEEE-754 bit fidelity, and row/column
    framing for `initial_simplex` and `direc`.
- **Workspace crates.io publisher ([#8](https://github.com/Dicklesworthstone/frankenscipy/issues/8)):**
  - Rewrote `scripts/publish_crates_io.sh` to derive package names, versions,
    and a leaves-first topological order from locked `cargo metadata`, verify
    exact crates.io version presence, require verified publishing by default,
    continue cleanly across all 19 crates, and emit a per-package summary.
- **Numerical robustness across crates:**
  - Dense fast-path solve certification (`1b9c5ec00`), Jacobi SVD scaling
    (`bdf87c589`), Frechet derivative scaling (`c44c46be9`), global quadrature
    error control and stable sampled Simpson/tanh-sinh integration (`61293f1ae`,
    `2ccc36628`, `477efa9ab`, `df8e3a0eb`, `c7b336e11`), extreme-scale root
    finding (`6bc448117`, `e69088208`), LSQR/LSMR scaling and stationarity
    (`1f808c95a`, `81b747b5b`, `fb87df460`), and robust least-squares scaling
    (`fabc9b03d`, `8c98147cf`, `c47e207d1`, `e4b4c022d`, `40899bb16`,
    `ab6595534`).
- **Dependencies and security audit:**
  - Upgraded `asupersync` 0.6.2 -> 0.7.0, `ftui` 0.9.0 -> 0.11.0, `zip` 9.0.3
    -> 9.8.1 (fixes `RUSTSEC-2026-0548`), `toml` 1.1.8 -> 1.2.2, `rand` 0.10.3
    -> 0.10.4, `arbitrary` 1.4.2 -> 1.5.0 (in `fuzz/`), and refreshed
    transitive lockfiles (`ctutils` 0.4.8 fixing `RUSTSEC-2026-0385`, `rustix`
    1.1.6 fixing `RUSTSEC-2026-0486`, `chacha20` 0.10.2 replacing yanked
    versions). Both root `Cargo.lock` and `fuzz/Cargo.lock` pass `cargo audit`
    with 0 vulnerabilities and 0 warnings while preserving the default Linux
    Tokio ban.

### Known limits

- **Platform dependencies:** registry metadata still includes a conditional
  Tokio edge under `wasm-bindgen-futures`' unstable Emscripten configuration,
  inactive on default Linux and macOS graphs
  ([#15](https://github.com/Dicklesworthstone/frankenscipy/issues/15)).
  *Update in 0.5.2:* #15 is closed; see the 0.5.2 known limits.
- **Earlier follow-up design work:** broader N-D geometry above dimension 8
  ([#2](https://github.com/Dicklesworthstone/frankenscipy/issues/2)),
  full scale-invariant `Covariance` decomposition parity
  ([#3](https://github.com/Dicklesworthstone/frankenscipy/issues/3)),
  high-dimensional extreme-concentration `VonMisesFisher` sampling
  ([#4](https://github.com/Dicklesworthstone/frankenscipy/issues/4)),
  configurable aggregate MAT memory policies
  ([#6](https://github.com/Dicklesworthstone/frankenscipy/issues/6)),
  `sha2` 0.11 formatting migration for optional perf/ELF probes
  ([#9](https://github.com/Dicklesworthstone/frankenscipy/issues/9)),
  documented exact/integer oracle contract for `chisquare`/Benford
  ([#16](https://github.com/Dicklesworthstone/frankenscipy/issues/16)),
  non-AVX-512 BLAS-order status differences in `diff_opt_cobyla_minimize` `hs7`
  ([#17](https://github.com/Dicklesworthstone/frankenscipy/issues/17)),
  `diff_sparse_lobpcg` review tracking
  ([#18](https://github.com/Dicklesworthstone/frankenscipy/issues/18)),
  and historical credential-owner revocation
  ([#1](https://github.com/Dicklesworthstone/frankenscipy/issues/1)) remain open.
  *Update in 0.5.2:* #2, #4, #6 and #18 are closed; see the 0.5.2 known limits.

## [0.4.0] — 2026-10-14

### Added

- `fsci_linalg::complex`: complex128 dense linear algebra. It covers solve,
  LU, Cholesky, QR, Hessenberg, Schur, eig/eigh, SVD, lstsq, pinv, norm,
  expm, sqrtm and logm. `logm_real` and `sqrtm_real` return SciPy's complex
  result for real input with negative eigenvalues. 198 live-SciPy cases
  pass, worst relative error 6.8e-15
  ([`7ec9bee19`](https://github.com/Dicklesworthstone/frankenscipy/commit/7ec9bee195c94ac49566b7250180329f825b3d49)).
- `fsci_cluster::dendrogram`: the layout of SciPy's
  `dendrogram(Z, no_plot=True)` (icoord, dcoord, ivl, leaves, colours),
  with truncation, sorting, colour-threshold and label options. All 408
  compared layouts are exactly equal
  ([`637985850`](https://github.com/Dicklesworthstone/frankenscipy/commit/6379858508c13dacba918fef44b5fb51c3da223e)).
- `scipy.sparse.linalg` names:
  - `LinearOperator` and `aslinearoperator`, with SciPy's operator algebra;
  - `gcrotmk` and `lobpcg`
    ([`f2f6d2cea`](https://github.com/Dicklesworthstone/frankenscipy/commit/f2f6d2cead59024a543859281b018bbb4e734b6a));
  - `factorized`, `inv` and `LaplacianNd`
    ([`96e419658`](https://github.com/Dicklesworthstone/frankenscipy/commit/96e419658794c435555bcc2be64c55f0bece1e88));
  - `funm_multiply_krylov`
    ([`c49647c80`](https://github.com/Dicklesworthstone/frankenscipy/commit/c49647c803ad52ea4072e59ec39faa3945e7094d)).

  Each has live-SciPy diff tests
  ([`269a29e4b`](https://github.com/Dicklesworthstone/frankenscipy/commit/269a29e4be29137969ca5633389a98c7dedb3f17)).
- `fsci_fft::fftpack`: the `scipy.fftpack` pseudo-differential operators
  `diff`, `tilbert`, `itilbert`, `hilbert`, `ihilbert`, `cs_diff`,
  `sc_diff`, `ss_diff`, `cc_diff` and `shift`. 300 cases pass, worst
  relative error 7.8e-16
  ([`a2ada4878`](https://github.com/Dicklesworthstone/frankenscipy/commit/a2ada4878e83903154d3dd178cc37660b86c3029)).
- `fsci_linalg::interpolative::estimate_rank` (SciPy's `idd_estrank`) and
  `fsci_stats::trimmed_mean` (`mstats.trimmed_mean`)
  ([`e24feca41`](https://github.com/Dicklesworthstone/frankenscipy/commit/e24feca41fdf92c25a55ed57c14457ebd16fb0bd)).
- `fsci_runtime::deterministic_exp` and `deterministic_log10`, within 1 ulp
  of the correctly rounded value on every platform
  ([`d00db63ac`](https://github.com/Dicklesworthstone/frankenscipy/commit/d00db63ac9d4260c37870309a459f5e2d148206b)).

### Changed (breaking)

- **`linprog`** now has HiGHS's result shape. It is a bounded revised
  simplex with exact duals, plus a Mehrotra interior-point method with
  crossover. It takes `LinprogOptions` (method `Highs`, `HighsDs` or
  `HighsIpm`, `maxiter`, tolerances) instead of `maxiter: Option<usize>`.
  `LinprogResult` adds slack, con, status, message, nit, crossover_nit,
  and the `ineqlin`/`eqlin`/`lower`/`upper` residuals and marginals.
  - `maxiter = Some(0)` is now an iteration-limit result, not an error.
  - Crossed or wrong-side infinite bounds are now status-2 results, not
    `InvalidBounds` errors.
  - A non-optimal result has empty vectors and a NaN `fun` where SciPy
    returns None.
  - 102 live-SciPy outcomes compared, none failed
    ([`0f97e193d`](https://github.com/Dicklesworthstone/frankenscipy/commit/0f97e193de726e4feb2a4ca994ec5ba54e8dc785)).
- **`minimize(method=TrustConstr)`** is SciPy's trust-constr: the
  Byrd–Omojokun equality SQP and the trust-region interior point. It honours
  constraints and bounds instead of refusing them, and `trust_constr_full`
  returns the full `TrustConstrResult`. All 17 constrained cases agree with
  SciPy
  ([`5b4b3d948`](https://github.com/Dicklesworthstone/frankenscipy/commit/5b4b3d948a53a007302a754a110a892292e3d9d3)).
- **`cobyla` and `minimize(method=Cobyla)`** are Powell's COBYLA,
  transcribed from SciPy's PRIMA, with constraints and bounds. The compass
  search that used the name is gone. 24 of 25 live-SciPy cases are
  bit-identical
  ([`9ec3a5475`](https://github.com/Dicklesworthstone/frankenscipy/commit/9ec3a54755a137d285227882ed3eb4b64e64ad8b)).
- **`MinimizeMethodOptions`** gains the trust-constr and COBYLA options:
  `barrier_tol`, `initial_tr_radius`, `initial_constr_penalty`,
  `initial_barrier_parameter`, `initial_barrier_tolerance`,
  `factorization_method`, `finite_diff_rel_step`, `sparse_jacobian`,
  `rhobeg`, `catol` and `f_target`. Struct literals need
  `..Default::default()`.
- The sparse Krylov and eigen solvers take `&dyn LinearOperator`. A
  `&CsrMatrix` still coerces, so existing calls compile unchanged
  ([`f2f6d2cea`](https://github.com/Dicklesworthstone/frankenscipy/commit/f2f6d2cead59024a543859281b018bbb4e734b6a)).
- `matrix_balance` now permutes as LAPACK 3.12 `dgebal` does, and real `eig`
  uses that balancing
  ([`7ec9bee19`](https://github.com/Dicklesworthstone/frankenscipy/commit/7ec9bee195c94ac49566b7250180329f825b3d49)).

### Fixed

- **Platform-identical solves.** `solve`'s policy and solver portfolio used
  the platform libm, so a decision at a threshold could differ between
  glibc and macOS. Three changes fix this:
  - the decisions use deterministic exp and log10
    ([`d00db63ac`](https://github.com/Dicklesworthstone/frankenscipy/commit/d00db63ac9d4260c37870309a459f5e2d148206b));
  - the rcond estimate for matrices up to 4×4 uses one-sided Jacobi
    instead of nalgebra's SVD and its libm calls
    ([`ed84bdd15`](https://github.com/Dicklesworthstone/frankenscipy/commit/ed84bdd15e75e1257c624d12f90d1436f51e12d5));
  - `two_prod` is Dekker's TwoProduct instead of a fused multiply-add
    ([`ae52b6545`](https://github.com/Dicklesworthstone/frankenscipy/commit/ae52b65454841cd4976f6fbac907be0539508d9b)).
- The fsci-sparse and fsci-ndimage perf binaries build on aarch64
  ([`95fef4500`](https://github.com/Dicklesworthstone/frankenscipy/commit/95fef45004d9274786694dd2151ad123d9779849)).
- All-feature Clippy passes: the live-SciPy bench binaries had unused imports
  ([#10](https://github.com/Dicklesworthstone/frankenscipy/issues/10)).
- The resolver-frequency test passes with `spline-flags-const` on
  ([#12](https://github.com/Dicklesworthstone/frankenscipy/issues/12)).
- The five fuzz targets that missed the signed-distribution and `find_peaks`
  API changes compile again
  ([#11](https://github.com/Dicklesworthstone/frankenscipy/issues/11)).
- The conformance gate passes on the new code:
  - three `converged` literals in the new linalg and sparse code now name
    their `// status:` criterion;
  - the 13 new live-SciPy harnesses are anchored in the tolerance ratchet;
  - `diff_sparse_lobpcg` now bounds its stagnating case by SciPy's own
    one-ulp spread over a fixed set of moves. With a single draw, the bound
    depended on the BLAS kernel.
- Dependencies:
  - zip 9.0.3 hardens `.npz` archive reading;
  - serde_json 1.0.154, toml 1.1.8 and proptest 1.12.0
    ([`a268ed0b1`](https://github.com/Dicklesworthstone/frankenscipy/commit/a268ed0b19f1f2bc0f5e2f2c98aed0889a718658)).

### Known limits

- **Platform dependencies:** registry metadata still includes a Tokio
  dependency under `wasm-bindgen-futures`' unstable Emscripten
  configuration. It is inactive in the default Linux graph
  ([#15](https://github.com/Dicklesworthstone/frankenscipy/issues/15)).
  *Update in 0.5.2:* #15 is closed; see the 0.5.2 known limits.
- **Earlier hardening work:**
  - geometry above the documented bounds and covariance decomposition
    parity ([#2](https://github.com/Dicklesworthstone/frankenscipy/issues/2),
    [#3](https://github.com/Dicklesworthstone/frankenscipy/issues/3));
  - von Mises-Fisher sampling at extreme concentration
    ([#4](https://github.com/Dicklesworthstone/frankenscipy/issues/4));
  - minimizer audit fingerprints
    ([#5](https://github.com/Dicklesworthstone/frankenscipy/issues/5));
  - an aggregate MAT allocation limit
    ([#6](https://github.com/Dicklesworthstone/frankenscipy/issues/6)).

  All of these remain open.
  *Update in 0.5.2:* of these, only #3 is still open.
- **Publishing:** credential-owner revocation is still needed
  ([#1](https://github.com/Dicklesworthstone/frankenscipy/issues/1)). The
  optional batch publisher keeps its version and early-exit defects, and its
  order puts `fsci-integrate` before `fsci-sparse`, which it depends on
  ([#8](https://github.com/Dicklesworthstone/frankenscipy/issues/8)). The
  0.4.0 crates were published one at a time in dependency order.
- **Dependencies:** source and ELF identity probes keep SHA-2 0.10
  ([#9](https://github.com/Dicklesworthstone/frankenscipy/issues/9)).
- **Statistics:**
  - `NchypergeomWallenius`, `LogSeries`, `RandInt` and `Zipfian` inherit an
    unsupported fitting fallback; use `try_fit`
    ([#14](https://github.com/Dicklesworthstone/frankenscipy/issues/14));
  - the chi-square and Benford entry points have no documented exact or
    integer contract yet
    ([#16](https://github.com/Dicklesworthstone/frankenscipy/issues/16)).
- **`linprog`:** dense rows only, with no presolve or scaling. `HighsDs` is a
  primal simplex, so where several vertices or duals are optimal its answer
  can differ from HiGHS's while being equally optimal. Iteration counts
  differ from HiGHS's.
- **trust-constr:** with finite-difference derivatives, iteration counts can
  differ from SciPy's by a few, because OpenBLAS kernels round differently
  from fsci's loops.
- **COBYLA:** fsci follows OpenBLAS's SkylakeX evaluation order. On hosts where
  NumPy and SciPy use other kernels (Haswell, Zen and older), borderline
  problems can end with a different status. For example, in hs7 fsci stops
  `Infeasible` at maxcv 4e-8 against catol 1.49e-8, while SciPy on Haswell
  kernels reports success
  ([#17](https://github.com/Dicklesworthstone/frankenscipy/issues/17)).

## [0.3.0] — 2026-10-04

### Added

- Expanded LSODA/QUADPACK integration, boundary-value collocation, FITPACK
  smoothing, optimization and sparse solvers.
- Added Level 4/5 MAT-file I/O, N-dimensional geometry, covariance
  representations and multivariate distribution sampling.
- Added compared-case ledgers and an independently regenerated symbol census
  to expose empty comparisons and incomplete coverage.

### Changed and fixed

- GMRES `max_iter` now counts restart cycles. With the default restart of 20,
  `Some(500)` permits up to 500 cycles, rather than 500 total inner steps.
  Result `iterations` still reports actual inner Arnoldi steps, including
  batched and CASP-selected GMRES. Other solver budget units are unchanged.
  Qualified against the pinned SciPy oracle
  ([#13](https://github.com/Dicklesworthstone/frankenscipy/issues/13)).
- Refuse unsupported geometry dimensions before exponential allocation:
  ConvexHull/HalfspaceIntersection support 2–8 dimensions; Delaunay/Voronoi
  support 2–7 because their predicates use a lifted dimension
  ([#2](https://github.com/Dicklesworthstone/frankenscipy/issues/2)).
- Validate Cholesky row shapes before indexing and preserve tiny positive
  diagonal/factor scales in covariance rank, determinant and whitening
  ([#3](https://github.com/Dicklesworthstone/frankenscipy/issues/3)).
- Add validated von Mises-Fisher `try_rvs`, stable circular sampling regimes
  and safe refusal of unqualified concentration ranges. Legacy `rvs`
  documents its panic on invalid or unsupported input
  ([#4](https://github.com/Dicklesworthstone/frankenscipy/issues/4)).
- Bound header-only MAT character/String and sparse-pointer allocations to
  16 MiB ([#6](https://github.com/Dicklesworthstone/frankenscipy/issues/6));
  validate original matrix entries before selected-triangle mirroring in
  solve/inverse paths
  ([#7](https://github.com/Dicklesworthstone/frankenscipy/issues/7)).
- Remove the publisher's embedded credential fallback and require an existing
  token ([#1](https://github.com/Dicklesworthstone/frankenscipy/issues/1)).

### Known limits

- Complete registry metadata includes a pre-existing Tokio dependency under
  the explicit unstable Emscripten configuration of `wasm-bindgen-futures`.
  This branch is inactive in the default Linux graph; all-platform async-ban
  compliance remains unqualified
  ([#15](https://github.com/Dicklesworthstone/frankenscipy/issues/15)).
- Geometry above the documented bounds and broader covariance decomposition
  parity need further work ([#2](https://github.com/Dicklesworthstone/frankenscipy/issues/2),
  [#3](https://github.com/Dicklesworthstone/frankenscipy/issues/3)).
- Von Mises-Fisher sampling at dimension four and above refuses `kappa > 1e6`;
  extreme-concentration accuracy, seed-stream parity and near-unit mean
  direction handling remain unqualified
  ([#4](https://github.com/Dicklesworthstone/frankenscipy/issues/4)).
- Minimizer audit fingerprints omit some method-specific options
  ([#5](https://github.com/Dicklesworthstone/frankenscipy/issues/5)). The MAT
  header bounds do not provide an aggregate allocation/decompression limit
  ([#6](https://github.com/Dicklesworthstone/frankenscipy/issues/6)).
- Credential-owner revocation remains necessary
  ([#1](https://github.com/Dicklesworthstone/frankenscipy/issues/1)). The
  optional batch publisher retains version/early-exit defects
  ([#8](https://github.com/Dicklesworthstone/frankenscipy/issues/8)).
- Direct source/ELF identity probes retain SHA-2 0.10.9 pending the 0.11
  formatter migration ([#9](https://github.com/Dicklesworthstone/frankenscipy/issues/9)).
- Optional benchmark lint, fuzz adapters and the `spline-flags-const`
  instrumentation test have separate known failures
  ([#10](https://github.com/Dicklesworthstone/frankenscipy/issues/10),
  [#11](https://github.com/Dicklesworthstone/frankenscipy/issues/11),
  [#12](https://github.com/Dicklesworthstone/frankenscipy/issues/12)).
- `NchypergeomWallenius`, `LogSeries`, `RandInt` and `Zipfian` inherit an
  unsupported fitting fallback. Use fallible `try_fit`; the convenience
  `fit` wrapper panics on errors as documented
  ([#14](https://github.com/Dicklesworthstone/frankenscipy/issues/14)).

## [0.2.0] — 2026-09-12

- Published all 19 workspace crates (`fsci-arrayapi`, `fsci-cluster`, `fsci-conformance`,
  `fsci-constants`, `fsci-datasets`, `fsci-fft`, `fsci-integrate`, `fsci-interpolate`,
  `fsci-io`, `fsci-linalg`, `fsci-ndimage`, `fsci-odr`, `fsci-opt`, `fsci-runtime`,
  `fsci-signal`, `fsci-sparse`, `fsci-spatial`, `fsci-special`, `fsci-stats`) to crates.io
  from tag [`v0.2.0`](https://github.com/Dicklesworthstone/frankenscipy/releases/tag/v0.2.0)
  under `#![forbid(unsafe_code)]` (`nightly-2026-08-31`).
- Restructured CI into G0/G1 push fast lanes and G2–G9 scheduled / `workflow_dispatch`
  conformance, oracle-capture, E2E, perf-smoke, RaptorQ decode-proof and tolerance-ratchet
  lanes (`frankenscipy-liel6`).

## [0.1.0] — 2026-09-08

- Initial GitHub source release [`v0.1.0`](https://github.com/Dicklesworthstone/frankenscipy/releases/tag/v0.1.0)
  covering the 19-crate workspace and 18 `FSCI-P2C-*` conformance packets.

## Historical development through 2026-08-19 (pre-tag history)

The crate inventory below is the 2026-05-16 snapshot (19 crates). The
waves after it cover **2026-05-17 through 2026-08-19**:
**5,455 non-merge commits**, bringing `main` to **8,790** non-merge / **8,798**
total commits at that cutoff.

### 2026-08-19 — Repo-janitor docs-reorg

Root planning and parity documents moved into [`docs/planning/`](docs/planning/).

### Delivered capability

- Planning/parity markdown no longer occupies the repo root; canonical paths are under `docs/planning/`.
- vs-SciPy campaign continues on `main` with no tags or GitHub Releases.

### Closed workstreams

- Tracker: [`.beads/issues.jsonl`](https://github.com/Dicklesworthstone/frankenscipy/blob/main/.beads/issues.jsonl).

Live janitor commits:

- [`fb631afa09`](https://github.com/Dicklesworthstone/frankenscipy/commit/fb631afa09f898bb8260b5318cabc2037de59008)
  untrack skill-loop scratch; move `COMPREHENSIVE_SPEC_FOR_FRANKENSCIPY_V1.md`,
  `PLAN_TO_PORT_SCIPY_TO_RUST.md`, `PROPOSED_ARCHITECTURE.md`, and
  `SPEC_CROSSWALK_FRANKENSQLITE_TO_FRANKENSCIPY.md` into `docs/planning/`.
- [`c754f9e1a9`](https://github.com/Dicklesworthstone/frankenscipy/commit/c754f9e1a901549f72ff69ac765f465299267e23)
  drop agent-identity leaks and root scratch artifacts.
- [`115467ec9c`](https://github.com/Dicklesworthstone/frankenscipy/commit/115467ec9c286219e9aebf5d3eb19daa2e86903e)
  move remaining root planning/parity docs:
  `FEATURE_PARITY.md`, `EXHAUSTIVE_LEGACY_ANALYSIS.md`,
  `EXISTING_SCIPY_STRUCTURE.md`, `MASTER_EXECUTION_TODO.md`,
  `PARITY-COVERAGE.md`, `PHASE2C_EXTRACTION_PACKET.md`, and
  `UPGRADE_LOG.md` → `docs/planning/`.

Canonical paths: [`docs/planning/FEATURE_PARITY.md`](docs/planning/FEATURE_PARITY.md),
[`docs/planning/EXHAUSTIVE_LEGACY_ANALYSIS.md`](docs/planning/EXHAUSTIVE_LEGACY_ANALYSIS.md),
[`docs/planning/EXISTING_SCIPY_STRUCTURE.md`](docs/planning/EXISTING_SCIPY_STRUCTURE.md).

### May 17 – August 19, 2026: vs-SciPy performance campaign, remaining surface, measurement integrity

The previous changelog cut (2026-05-16) closed V1 surface buildout. The
uncovered window is **not** another 3,000-function port: 2,012 of 5,455
commits are `perf`, plus 682 `fix`, 670 `docs`, 503 `test`, 479 `feat`.
June is the peak (2,597 commits). Themes:

- **Vs-incumbent kernels.** Measured wins against live SciPy, not
  self-speedups: integer-exponent batched `minkowski_distance` (4–12×),
  parallel Kaiser/Hann family windows (17–20×), parallel Bessel dispatch
  (~11–25×, byte-identical), `kendall_distance` merge-sort inversions
  (42–168×, `O(n²)→O(n log n)`), `clarkson_woodruff_transform` implicit
  CountSketch (345× vs explicit), `solve_toeplitz_many` (9–18×),
  `wofz` Weideman rational (2–4× loss → parity–1.2× win),
  `gammaincinv` iterate-break (`chdtri` 4.35× loss → 1.3–3.2× win),
  `hilbert_many` (1.7–5.7×), `itairy_many`/`pbdv_many` gapfill (7.4–28×).
- **Cholesky / eig / sparse factor campaign.** Blocked-Cholesky panel/TRSM
  accounting (`gykw5`), Francis QR as an eig fallback that recovers 230
  non-convergent cases then un-shipped as the default because it broke
  `butter` ([`8a82fee7f`](https://github.com/Dicklesworthstone/frankenscipy/commit/8a82fee7f)),
  supernodal/splu two-pointer merge, sparse `spsolve` banded routes
  restored after an accidental rustfmt deletion.
- **Remaining SciPy surface.** Late-window `feat` work: `root_nonlin` and
  the Broyden/Anderson/Krylov Jacobian family, `goodness_of_fit`,
  `NumericalInverseHermite` (UNU.RAN HINV), `RatioUniforms` /
  `TransformedDensityRejection` / `DiscreteAliasUrn`, `truncate` /
  `order_statistic`, Mathieu coefficients, `line_search`, MatrixNormal,
  stats distances/losses (`xlogy`, Bray-Curtis, Huber, KL).
- **Correctness that the harness actually caught.** `simpson` silently
  swapped in trapezoid on a fine grid
  ([`c419c4cbea`](https://github.com/Dicklesworthstone/frankenscipy/commit/c419c4cbea));
  `TruncNormal` pdf cancellation on `[30,40]` (`45de1`); `sos2zpk`
  deleted roots at the origin; `lsqr`/`lsmr` default iteration limits
  now match SciPy (`zwi1v`); `tiecorrect` grouped ties by a `1e-10`
  tolerance on a public API (`clttw`).
- **Certified keep / reject.** `zdom3` KEEP: a 124.7× sparse loss became
  an 84.2× win vs live SciPy
  ([`206c4c1f5`](https://github.com/Dicklesworthstone/frankenscipy/commit/206c4c1f5));
  `TruncWeibullMin` 46.6× vs live SciPy (`bxnn7`); Cholesky 1.204× at
  `n=2048` (`8l8r1.151`). Several threading/SYRK levers were measured
  and rejected (partition ceiling, surgical matmul gate, persistent-pool
  TRSM).
- **Measurement integrity.** Tautological `BINARY_BUILD_ROUTE` checks
  replaced; host-pinned conversion beads unblocked from the wrong
  diagnosis; load-ceiling on the Cholesky harness so a passing A/A null
  could no longer certify a 1.5×-wrong cell.

**Representative commits**

- [`825b6b1c96`](https://github.com/Dicklesworthstone/frankenscipy/commit/825b6b1c96) `clarkson_woodruff_transform` implicit CountSketch
- [`7ba1b38695`](https://github.com/Dicklesworthstone/frankenscipy/commit/7ba1b38695) integer-exponent batched Minkowski
- [`8634e76ace`](https://github.com/Dicklesworthstone/frankenscipy/commit/8634e76ace) parallel Bessel dispatch
- [`a53138be60`](https://github.com/Dicklesworthstone/frankenscipy/commit/a53138be60) `kendall_distance` inversions
- [`f89428c3cc`](https://github.com/Dicklesworthstone/frankenscipy/commit/f89428c3cc) Faddeeva `wofz` Weideman rational
- [`4c52efdb2`](https://github.com/Dicklesworthstone/frankenscipy/commit/4c52efdb2) Francis QR real Schur (sez4r)
- [`13dc3852a`](https://github.com/Dicklesworthstone/frankenscipy/commit/13dc3852a) `goodness_of_fit`
- [`47757cb6f`](https://github.com/Dicklesworthstone/frankenscipy/commit/47757cb6f) NumericalInverseHermite
- [`206c4c1f5`](https://github.com/Dicklesworthstone/frankenscipy/commit/206c4c1f5) `zdom3` KEEP 84× vs live SciPy
- [`c419c4cbea`](https://github.com/Dicklesworthstone/frankenscipy/commit/c419c4cbea) simpson/trapezoid silent swap

### Workspace crates (19 crates, ~140,000 lines of Rust source plus ~370,000 additional lines of tests, harnesses, and conformance fixtures)

| Crate | First commit | Lines | Purpose |
|---|---|---|---|
| `fsci-linalg` | 2026-02-13 | ~12,100 | Dense and structured linear algebra; CASP-driven solver selection; expm/logm/sqrtm/funm; Sylvester, Lyapunov, continuous and discrete algebraic Riccati |
| `fsci-sparse` | 2026-02-13 | ~13,600 | CSR/CSC/COO/BSR/DIA/DOK/LIL formats; spsolve/splu/spilu; CG, GMRES, LGMRES, BiCGSTAB, MINRES, QMR, LSQR, LSMR; eigs/eigsh/svds; graph algorithms (Dijkstra, Bellman-Ford, MST, PageRank, RCM, centrality) |
| `fsci-integrate` | 2026-02-13 | ~9,400 | `solve_ivp` (RK23/RK45/DOP853/BDF/Radau/LSODA), `odeint`, `solve_bvp`, `quad`, `dblquad`, `tplquad`, `nquad`, Gauss-Legendre, Romberg, Monte Carlo, QMC quadrature |
| `fsci-interpolate` | 2026-03-14 | ~6,300 | `interp1d`, `CubicSpline`, `BSpline`, `Akima`, `PCHIP`, `CubicHermiteSpline`, `RegularGridInterpolator`, `griddata`, Krogh and barycentric interpolators, polynomial arithmetic |
| `fsci-opt` | 2026-02-13 | ~15,100 | `minimize` (Nelder-Mead, BFGS, CG, Powell, L-BFGS-B, Newton-CG, TNC, COBYLA, SLSQP, trust-ncg/krylov/exact/constr, dogleg), `root` (brentq, brenth, ridder, toms748, newton, halley, broyden1/2, anderson, lm_root), `curve_fit`, `least_squares`, global (DE, basinhopping, dual annealing, SHGO, PSO, brute), LP/MILP, `linear_sum_assignment` |
| `fsci-fft` | 2026-02-13 | ~5,600 | Cooley-Tukey mixed-radix, Bluestein for non-power-of-2, RFFT, n-D transforms, DCT/DST I-IV, Hilbert, FHT, plan cache with admission policy |
| `fsci-signal` | 2026-03-15 | ~17,200 | Windows, filter design (Butter/Cheby1/Cheby2/Ellip/Bessel, ZPK forms, lp2lp/lp2hp/lp2bp/lp2bs), `firwin`/`firls`/`remez`, `lfilter`/`filtfilt`/SOS application, Welch/periodogram/coherence/CSD, `find_peaks`, Hilbert analytic signal, CWT, wavelets (Daub, Morlet, Ricker), `chirp`, `detrend`, MFCC/mel/chroma |
| `fsci-spatial` | 2026-03-15 | ~5,600 | KDTree/cKDTree, `pdist`/`cdist`/`distance_matrix`, ConvexHull, Delaunay, Voronoi, HalfspaceIntersection, Hungarian linear assignment, directed Hausdorff |
| `fsci-special` | 2026-02-13 | ~33,000 | Gamma (digamma/polygamma/pentagamma/factorialk), beta, erf, Bessel (j/y/i/k/hankel/spherical), Airy, hypergeometric (0F1/1F1/2F1 with CASP branch selection), elliptic (ellipk/e/j and Carlson RC/RF/RJ/RD/RG), zeta, dawsn, Struve, modified Struve, sph_harm, orthogonal polynomials (Legendre, Cheby T/U/C/S, Hermite, Laguerre, Jacobi, Gegenbauer, shifted variants), Voigt profile, log1pmx/powm1/cosm1 |
| `fsci-stats` | 2026-03-14 | ~49,900 | 80+ continuous distributions and 15+ discrete distributions, each with PDF/CDF/SF/PPF/mean/var/skewness/kurtosis/entropy (closed-form where derivable, numerical otherwise); hypothesis tests (t-tests, KS, Shapiro, Mann-Whitney, Wilcoxon, ANOVA, chi-square); correlation (Pearson/Spearman/Kendall); regression; bootstrap; permutation tests; `gaussian_kde`; Box-Cox; QMC engines (Sobol, Halton, Latin Hypercube, discrepancy variants) |
| `fsci-arrayapi` | 2026-02-13 | ~3,500 | Contract-first Array API backend (`backend.rs`, `broadcast`, `creation`, `indexing`, `audit`) with integration seams for linalg, opt, sparse |
| `fsci-conformance` | 2026-02-13 | ~31,400 (lib + 7 bins) + 767 test files | 3-lane differential harness (self-check, SciPy-oracle, dispatch), RaptorQ evidence packs, parity reports, golden journey artifacts; binaries: `conformance_dashboard`, `e2e_orchestrator`, `fixture_regen`, `live_oracle_capture`, `benchmark_gate`, `raptorq_sidecar`, `tolerance_lint` |
| `fsci-runtime` | 2026-02-13 | ~1,750 | CASP solver portfolio, conformal calibrator, loss matrix, evidence ledger, audit trail, strict vs hardened mode |
| `fsci-cluster` | 2026-03-24 | ~3,200 | `kmeans` and `kmeans++`, DBSCAN, hierarchical linkage, dendrogram, `fcluster`, silhouette, Davies-Bouldin, Calinski-Harabasz |
| `fsci-constants` | 2026-03-24 | ~960 | CODATA 2022 physical constants, SI prefixes, mathematical constants, unit conversions |
| `fsci-ndimage` | 2026-03-23 | ~3,900 | `uniform_filter`, `gaussian_filter`, `median_filter`, `minimum_filter`, `maximum_filter`, `convolve`/`correlate`, morphology (erosion/dilation/opening/closing/binary), `label`, `find_objects`, distance transforms, `affine_transform`, `rotate`, `zoom`, `shift`, Sobel/Prewitt/Laplace edge detectors, histograms and extrema by label |
| `fsci-io` | 2026-03-23 | ~5,300 | `savemat`/`loadmat` (MATLAB v4 and v5), `mmread`/`mmwrite` (Matrix Market), WAV read/write, NetCDF (simplified), IDL `readsav`, Fortran sequential unformatted reader |
| `fsci-odr` | 2026-05-03 | ~1,300 | Orthogonal Distance Regression — `ODR` driver, `Model`, `Data`, `Output`; explicit/implicit models, weighted, multi-response |
| `fsci-datasets` | 2026-05-03 | ~600 | Deterministic embedded fixtures matching SciPy shapes: `ascent`, `face` (RGB and gray), `electrocardiogram` |

---

## March 22 – May 16, 2026: V1 surface buildout and conformance saturation

The window from the previous changelog cut (2026-03-21, 152 commits) through 2026-05-16
added **3,164 commits** and closed **2,404 beads**. Six new crates landed
(`fsci-cluster`, `fsci-constants`, `fsci-ndimage`, `fsci-io`, `fsci-odr`,
`fsci-datasets`); the workspace grew from 13 crates and ~66,000 lines of Rust
to 19 crates and ~140,000 lines. The dominant work patterns:

- **SciPy-parity surface expansion.** Hundreds of distinct `scipy.*` functions
  were ported across every domain crate: 60+ continuous and discrete
  distributions in `fsci-stats`, the full Carlson elliptic family
  (RC/RF/RJ/RD/RG) in `fsci-special`, the ZPK filter-transform family
  (`lp2lp_zpk`/`lp2hp_zpk`/`lp2bp_zpk`/`lp2bs_zpk`/`bilinear_zpk`) and analog
  prototypes (`buttap`, `cheb1ap`, `cheb2ap`, `ellipap`, `besselap`) in
  `fsci-signal`, Daubechies wavelet coefficients, the four scratched-up Carlson
  integrals, Krogh and barycentric polynomial interpolators in
  `fsci-interpolate`, and full `ndimage` filter/morphology/measurement coverage.
- **Conformance saturation.** The `fsci-conformance` test surface grew from a
  few packets to **767 integration test files** organized into 17+ artifact
  packets (`FSCI-P2C-001` through `FSCI-P2C-018`, plus legacy `P2C-001` through
  `P2C-016`). Each function ported in the period received at least one parity,
  property, or metamorphic harness — usually all three. The dominant commit
  pattern in the period is `test(fsci-conformance): scipy parity for <symbol>`
  paired with a beads close.
- **Distribution moment closure.** Every concrete distribution in
  `fsci-stats` (continuous and discrete) now ships explicit
  `skewness()`/`kurtosis()`/`entropy()` implementations: closed-form where
  derivable, numerical-helper-backed (Simpson on PDF, quantile-space Simpson,
  raw-moment integrals, polygamma cumulants) where not, and documented
  `f64::NAN` for heavy-tail families where moments diverge. Several wrong
  formulas surfaced and were corrected during the push — notably
  `GenHalfLogistic` mean/var, `TruncWeibullMin` Simpson endpoint bias (replaced
  with a closed-form incomplete-gamma identity, ~370× faster **than the Simpson
  quadrature it replaced** — a self-speedup against our own previous code, not a
  comparison against SciPy), and `HalfCauchy.mean/var` (now returns `+INFINITY`
  to match SciPy).
- **CASP coverage.** Branch coverage tests were added for the runtime CASP
  decision matrix (`runtime close_within_tol`, `decision_loss_matrix`
  constants, `select_minimize_method`, sparse CASP iterative selector,
  hypergeometric branch selector for `hyp1f1`/`hyp2f1`).
- **Deadlock and concurrency fixes.** Three structural concurrency bugs in
  long-running tests were fixed: `fsci-integrate adaptive_gk15`/`gk15_vec`
  short-circuited on NaN/Inf integrands instead of spinning to the 2^limit
  subdivision wall ([frankenscipy-t45u3](https://github.com/Dicklesworthstone/frankenscipy/commit/b1db88ac));
  `fsci-sparse lgmres_inner` now increments `k` before breaking on lucky
  breakdown so the outer loop terminates on identity-like operators
  ([frankenscipy-3yrl6](https://github.com/Dicklesworthstone/frankenscipy/commit/c30a45ba));
  the `fsci-fft` plan cache acquired a crate-private test lock so `plan.rs` and
  `transforms.rs` tests no longer race
  ([frankenscipy-lw3rl](https://github.com/Dicklesworthstone/frankenscipy/commit/826f02cf)).
  The conformance writer for `parity_report.{json,raptorq.json,decode_proof.json}`
  was also serialized through a process-global mutex
  ([frankenscipy-prngc](https://github.com/Dicklesworthstone/frankenscipy/commits/main?after=)).
- **Documentation and lint sweeps.** Math-notation doc comments across
  `fsci-stats`/`fsci-signal`/`fsci-constants`/`fsci-fft` were wrapped in
  backticks to silence rustdoc's broken-intra-doc-link and unclosed-HTML-tag
  warnings; `excessive_precision` (40 literals) and `collapsible_if` (151
  files) were swept clean. The workspace is **warning-free** across build,
  test, fuzz, and doc surfaces as of 2026-05-16.
- **Defect ledger.** Three open defects were filed and remain on the backlog
  at cut: [`frankenscipy-r1vok`](https://github.com/Dicklesworthstone/frankenscipy/commit/e5f353b5)
  (periodogram/welch O(N) normalization divergence),
  [`frankenscipy-cw6k2`](https://github.com/Dicklesworthstone/frankenscipy/commit/a2c47604)
  (iirnotch/iirpeak r approximation),
  [`frankenscipy-ot7tm`](https://github.com/Dicklesworthstone/frankenscipy/commit/7d19a662)
  (gausspulse √2 envelope drift).

The following per-crate sections list the structural additions in this window.
Earlier work (2026-02-13 through 2026-03-21) is preserved in the per-domain
sections further below.

### `fsci-cluster` (NEW, 2026-03-24)

- KMeans (Lloyd's with kmeans++ initialization), DBSCAN, hierarchical
  agglomerative linkage, dendrogram, `fcluster`, silhouette coefficient,
  Davies-Bouldin and Calinski-Harabasz indices. SciPy-oracle parity harness in
  `fsci-conformance` for linkage helpers, kmeans property tests, DBSCAN
  property coverage.

### `fsci-constants` (NEW, 2026-03-24)

- CODATA 2022 physical constants, SI prefixes, mathematical constants
  (`pi`, `e`, `euler_gamma`, etc.), and `convert_*` unit conversions. Full
  SciPy parity surface; conformance harness `diff_constants_physical`,
  `diff_constants_conversions`, `diff_constants_value_lookup`.

### `fsci-ndimage` (NEW, 2026-03-23)

- Convolution and correlation kernels, uniform/gaussian/median/min/max
  filters, generic filter with closure-driven kernels, binary and grayscale
  morphology (erosion, dilation, opening, closing, hit-or-miss), connected
  component labeling (`label`, `find_objects`), Euclidean distance transform,
  affine transform, rotate, zoom, shift, and Sobel/Prewitt/Laplace edge
  detectors. Histograms and extrema indexed by label.

### `fsci-io` (NEW, 2026-03-23)

- `savemat`/`loadmat` for MATLAB v4 and v5, including compressed and struct
  arrays. Matrix Market `mmread`/`mmwrite` for dense and sparse. WAV PCM and
  IEEE-float read/write. Simplified NetCDF reader. IDL `.sav` reader. Fortran
  sequential unformatted reader
  ([frankenscipy-afvx9](https://github.com/Dicklesworthstone/frankenscipy/commit/1b2ac0eb)).

### `fsci-odr` (NEW, 2026-05-03)

- Orthogonal Distance Regression driver matching SciPy's `scipy.odr` API:
  `ODR`, `Model`, `Data`, `Output`, with explicit and implicit models,
  weighted fits, and multi-response support.

### `fsci-datasets` (NEW, 2026-05-03)

- Deterministic embedded sample fixtures matching SciPy shapes: `ascent()`,
  `face(gray=…)`, `electrocardiogram()`. Used by examples, doctests, and
  performance benchmarks.

### `fsci-stats` distribution coverage push (Mar–May 2026)

- **New distributions ported from SciPy** (selected highlights, full list in
  beads `frankenscipy-*`):
  `wrapcauchy`, `skewcauchy`, `skewnorm`, `exponpow`, `truncpareto`,
  `truncexpon`, `truncweibull_min`, `truncnorm` refinements, `irwinhall`,
  `rdist`, `recipinvgauss`, `kstwobign`, `kappa3`, `kappa4`, `burr` (Type III
  and Type XII), `weibull_max`, `powerlognorm`, `boltzmann`, `planck`,
  `yulesimon`, `zipfian`, `fisk` / `loglogistic`, `genlogistic`, `loggamma`,
  `gennorm`, `halfgennorm`, `genextreme`, `genpareto`, `arcsine`,
  `semicircular`, `cosine`, `anglit`, `hypsecant`, `crystalball`, `argus`,
  `johnsonsu`, `johnsonsb`, `pearson3`, `exponnorm`, `fatiguelife`,
  `inversegaussian`, `bradford`, `tukeylambda`, `rice`, `nakagami`, `levy_l`,
  and more.
- **Closed-form skewness and kurtosis** for ~50 continuous and ~10 discrete
  distributions; numerical fallbacks (Simpson on PDF, quantile-space Simpson,
  raw-moment integrals, polygamma cumulants) for the remainder.
  Heavy-tail families (Alpha, etc.) document `NaN` explicitly when moments
  diverge.
- **Closed-form entropies** for ~60 continuous and ~10 discrete distributions
  (`Beta`, `ChiSquared`, `Chi`, `F`, `StudentT`, `InverseGamma`, `GenPareto`,
  `GenExtreme`, `Rayleigh`, `Maxwell`, `Levy`, `LevyLeft`, `Cauchy`,
  `HalfCauchy`, `Pareto`, `Lomax`, `Erlang`, `Gilbrat`, `DoubleWeibull`,
  `DoubleGamma`, `GenNorm`, `HalfGenNorm`, `RDist`, `Fisk`/`Loglogistic`,
  `LogLaplace`, `GenHalfLogistic`, `Bradford`, `InvWeibull`, `PowerLaw`,
  `WeibullMax`, `FrechetR`, `Loguniform`, `Gompertz`, `Moyal`,
  `LaplaceAsymmetric`, `Nakagami`, `Trapezoid`, `GenLogistic`, `LogGamma`,
  `Pearson3`, `BetaPrime`, `TruncExpon`, `TruncPareto`, `VonMises`,
  `TruncNormal`, `SkewCauchy`, `WrapCauchy`, `IrwinHall`, …).
- **Simpson-based entropy** for `PowerNorm`/`PowerLognorm`/`JohnsonSU`/`JohnsonSB`
  /`ExponPow`/`ExponWeibull`/`KsTwoBign`/`TruncWeibullMin`/`Kappa3`/`Kappa4`
  /`CrystalBall`/`Argus`/`FatigueLife`/`SkewNorm`/`FoldedNormal`/`FoldedCauchy`
  /`Rice`/`TukeyLambda`/`NoncentralT`/`InverseGaussian`/`ExponNorm` and the
  `Burr`/`Mielke`/`RecipInvGauss`/`Alpha` arctan-compactified family.
- **Method-of-moments and MLE `fit()`** for ~30 distributions including
  `Erlang`, `Chi`, `Rice`, `Nakagami`, `Fisk`, `Bradford`, `Gilbrat`,
  `Gompertz`, `GenLogistic`, `GenNorm`, `HalfGenNorm`, `GenPareto`,
  `LogGamma`, `InverseGamma`, `InverseGaussian`, `ExponNorm`, `Levy`,
  `LevyLeft`, `LogLaplace`, `Loguniform`, `Anglit`, `CosineDistribution`,
  `Moyal`, `TruncExpon`, `Pearson3` (skew estimator), and the six
  parameterless distributions in one batch
  ([frankenscipy-hv9kw](https://github.com/Dicklesworthstone/frankenscipy/commit/1539c4de)).
- **`mode()` closed forms** for 27 continuous and 4 discrete distributions
  ([frankenscipy-tlw2q](https://github.com/Dicklesworthstone/frankenscipy/commit/91bbb954),
  [frankenscipy-rt24d](https://github.com/Dicklesworthstone/frankenscipy/commit/b8110d97),
  [frankenscipy-ckykz](https://github.com/Dicklesworthstone/frankenscipy/commit/d353b4a9)).
- **QMC engines**: full Latin Hypercube, Sobol, Halton; geometric
  discrepancy, centered L2, mixture L2, wraparound L2, L2-star, update
  rules, scaling
  ([frankenscipy-e5j6p](https://github.com/Dicklesworthstone/frankenscipy/commit/637f6327),
  [frankenscipy-aa2xz](https://github.com/Dicklesworthstone/frankenscipy/commit/0e5905f3)
  + companions).
- **Bug fixes** (representative):
  - `GenHalfLogistic.mean/var` replaced (wrong `(ψ(1/c+1) + γ)/c` formula
    that returned 3.0 at `c=0.5` outside the `[0, 2]` support) with Simpson
    on the substitution `u = (1−cx)^{1/c}`
    ([frankenscipy-snlpq adjacent](https://github.com/Dicklesworthstone/frankenscipy/commit/527bc55b)).
  - `TruncWeibullMin.mean/var` quadrature replaced with closed-form
    incomplete-gamma: `E[X^k] = e^{a^c}/s · Γ(k/c+1) · (P(k/c+1, b^c) − P(k/c+1, a^c))`,
    ~370× faster **than the Simpson quadrature it replaced**, and structurally
    exact. The ~370× is a self-speedup against our own previous implementation;
    it is **not** a speed claim against `scipy.stats.truncweibull_min`, which
    evaluates the same identity in its own `_munp`
    ([frankenscipy-b47bcc6e](https://github.com/Dicklesworthstone/frankenscipy/commit/b47bcc6e)).
    The incumbent number that WAS missing has since been measured
    (frankenscipy-bxnn7): on a three-row mean/variance summary, against the
    strongest of SciPy 1.17.1's three screened public arms, **SciPy /
    FrankenSciPy = 46.6× (CI95 [46.1, 51.6])** — same invocation, both arms
    pinned to one CPU and observed single-threaded, six-output parity to
    3.8e-15, A/A nulls 1.001 and 0.995. **Read that 46.6× with its own caveat:**
    the harness also measured SciPy's public `.stats()` path against SciPy's own
    private `_munp` and found the public wrapper costs **3.26× (CI95 [3.16,
    3.33])**, so roughly a third of the gap is Python call overhead in the
    incumbent's public API rather than arithmetic. Against SciPy's private
    routine the remaining advantage is about 14×.
  - `HalfCauchy.mean/var` now returns `+INFINITY` to match SciPy
    ([frankenscipy-59anq](https://github.com/Dicklesworthstone/frankenscipy/commit/aa1724bc)).
  - `Burr3`, `RecipInvGauss`, `Kappa3`, `ExponPow`, `PowerLognorm`,
    `TruncWeibullMin` all received closed-form or numerically integrated
    mean/var replacements during the audit.

### `fsci-special` expansion (Mar–May 2026)

- **Carlson elliptic family** complete: `elliprc`, `elliprf`, `elliprd`,
  `elliprg`, `elliprj`
  ([frankenscipy-ewuqd cluster](https://github.com/Dicklesworthstone/frankenscipy/commit/2e995e3f)).
- **Bessel-zero arrays**: `ai_zeros`, `bi_zeros`, `jn_zeros`, `yn_zeros`
  for the first k positive zeros.
- **Riccati-Bessel functions**: `riccati_jn` and `riccati_yn` value-and-derivative
  arrays.
- **Legendre arrays**: `lpn`/`lqn` (Legendre P/Q with derivatives), `lpmn`/`lqmn`
  (associated Legendre arrays).
- **Orthogonal polynomial roots/evaluations**: `roots_chebyc`, `roots_chebys`,
  `roots_sh_legendre`, `roots_sh_chebyt`, `roots_sh_chebyu`, `eval_chebyc`,
  `eval_chebys`, `eval_sh_jacobi`, `assoc_laguerre`.
- **Accurate-near-zero variants**: `log1pmx`, `powm1`, `cosm1`.
- **Profile / activation helpers**: `wofz_real`, `voigt_profile (γ=0)`,
  `tanpi`, `tklmbda` (Tukey-lambda CDF), `factorialk`.
- **Real-argument binomial**: `binom(n, k)` for real `n`
  ([frankenscipy-tb3ph](https://github.com/Dicklesworthstone/frankenscipy/commit/e47e9cd9)).
- **CASP branch selectors**: hypergeometric branch selection logic for
  `hyp1f1` and `hyp2f1`
  ([frankenscipy-d22cc0d1](https://github.com/Dicklesworthstone/frankenscipy/commit/d22cc0d1)).
- **Kelvin functions** `ber`/`bei`/`ker`/`kei` with SciPy parity tests.
- **Pentagamma** for LogGamma cumulants
  ([frankenscipy-04b3d79d](https://github.com/Dicklesworthstone/frankenscipy/commit/04b3d79d)).

### `fsci-signal` expansion (Mar–May 2026)

- **Analog prototypes**: `buttap` (Butterworth) and `cheb1ap` (Chebyshev I);
  the remaining Cheby II / Elliptic / Bessel prototypes are reachable via the
  full `cheby2` / `ellip` / `bessel` design entry points rather than a
  standalone `*ap` function.
- **Filter-order helpers**: `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`.
- **Lowpass-to-X ZPK and BA transforms**: `lp2lp_zpk`/`lp2lp`,
  `lp2hp_zpk`/`lp2hp`, `lp2bp_zpk`/`lp2bp`, `lp2bs_zpk`/`lp2bs`,
  `bilinear_zpk`.
- **Filter representation conversions**: `tf2zpk`, `zpk2tf`, `sos2tf`,
  `freqz_zpk`, `group_delay`, `group_delay_from_ba`, `unique_roots`,
  `normalize_filter`, `lfiltic`.
- **Wavelets**: `daub` (Daubechies coefficients), `morlet2`, Ricker.
- **Audio**: MFCC, mel filterbank, chroma feature extraction.
- **Window helpers**: `kaiser_atten`, `kaiser_beta`, Taylor and exponential
  windows, `general_hamming`.
- **Filter design**: full `iirfilter` dispatcher covering all five IIR
  families; `firls` FIR design.
- **Signal generators / pulses**: `chirp`, `sawtooth`, `unit_impulse`,
  `gauspuls`, `correlation_lags`.

### `fsci-linalg` expansion (Mar–May 2026)

- **Matrix equations**: discrete and continuous algebraic Riccati
  equations (`solve_discrete_are`, `solve_continuous_are`); Lyapunov;
  Sylvester.
- **Banded specialists**: `solveh_banded` across multiple band storage
  formats, `eig_banded`, `eigh_tridiagonal`.
- **Decomposition reconstruction tests**: QZ, LDL, Schur+Hessenberg, QR
  insert/delete/update with full SciPy parity.
- **Subspace and polar**: `subspace_angles`, `polar`, `orth`, `null_space`,
  refined with property-based reconstruction tests.
- **Structural constructors**: `block_diag`, `bmat`, `vstack`, `hstack`,
  `leslie`, `pascal`, `vander`, `hankel`, `helmert`, `random_spd`,
  `random_matrix`, `mat_allclose`.
- **Matrix functions** parity for `matrix_power`, `signm`.

### `fsci-sparse` expansion (Mar–May 2026)

- **Iterative solvers**: full Krylov suite covered by residual conformance —
  CG, BiCG, BiCGSTAB, CGS, GMRES, LGMRES (with lucky-breakdown termination
  fix), QMR, MINRES, LSQR, LSMR.
- **Eigensolvers**: `eigs`/`eigsh`/`svds` with sorting and conjugation
  properties verified.
- **Graph algorithms**: `dijkstra`, `bellman_ford`, `connected_components`,
  `minimum_spanning_tree`, `bfs_order`/`dfs_order`, `reverse_cuthill_mckee`,
  `pagerank`, centrality measures, clustering/diameter/eccentricity.
- **Format coverage**: `eye_rectangular` for non-square `eye`, diagonal
  construction `diags`, Kronecker product, stack/block builders, elementwise
  reductions, density/Frobenius/inner-product helpers, graph summary export.

### `fsci-integrate` expansion (Mar–May 2026)

- **Monte Carlo and QMC quadrature**: `monte_carlo_integrate`, `qmc_quad`.
- **Romberg and N-d quadrature**: `romberg`, `romb_func`, `nquad`,
  `quad_explain`, sample-form variants (`cumulative_trapezoid`,
  `simpson`/`trapezoid`/`romb`/Newton-Cotes on sample sequences).
- **`select_initial_step`** Hairer heuristic with full SciPy parity
  coverage.
- **`adaptive_gk15`/`adaptive_gk15_vec` deadlock fix** when the integrand
  returns non-finite values.
- **`odeint` closed-form parity** suite added in `fsci-conformance`.

### `fsci-opt` expansion (Mar–May 2026)

- **CASP `minimize` selector**: runtime algorithm selection for
  unconstrained minimization
  ([frankenscipy-0b5a2](https://github.com/Dicklesworthstone/frankenscipy/commit/638ad4d9)).
- **Property tests** added for COBYLA, augmented Lagrangian, projected
  gradient, simulated annealing, brute force + PSO, scalar bounded +
  trisection, line_search_wolfe1/2, constrained DE, TNC/SLSQP/Newton-CG/
  trust-constr, scalar root finders, `fsolve`, `lm_root`, `curve_fit`,
  numerical gradient/Jacobian/Hessian, NNLS/isotonic.
- **Hessian convenience**: `rosen_hess`, `rosen_hess_prod` SciPy parity.

### `fsci-interpolate` expansion (Mar–May 2026)

- **Cubic Hermite splines**: `CubicHermiteSpline` type and the
  `cubic_hermite_interpolate` free function.
- **Free-function interpolators matching `scipy.interpolate`**:
  `pchip_interpolate`, `akima1d_interpolate`, `krogh_interpolate`,
  `barycentric_interpolate`.
- **B-spline least squares**: `make_lsq_spline` parity across `k=1/3/5`.
- **Polynomial arithmetic helpers**: `polyfromroots`, polynomial value/
  derivative/ratval, polynomial-root parity, `interpn` grid-interpolator
  parity.

### `fsci-fft` expansion (Mar–May 2026)

- **n-D and DCT/DST n-D coverage**: `fftn`/`ifftn`, `rfftn`/`irfftn`,
  `fft2`/`ifft2`, `rfft2`/`irfft2`, `dctn`/`idctn`, `dstn`/`idstn` —
  all parity-verified.
- **Hilbert analytic signal** SciPy parity for `fft::hilbert`.
- **Plan-cache concurrency fix** ([frankenscipy-lw3rl](https://github.com/Dicklesworthstone/frankenscipy/commit/826f02cf)).
- **`fast_len` helpers** for choosing optimal transform lengths.

### `fsci-spatial` expansion (Mar–May 2026)

- **KDTree predicates**: `query_pairs`, `count_neighbors`.
- **Distance helpers**: `pdist_func`/`cdist_func`/`distance_matrix`,
  weighted distances, distance-matrix validators.
- **Convex hull and Voronoi** parity coverage for boundary cases.

### `fsci-conformance` saturation (Mar–May 2026)

- **3-lane harness** stabilized: self-check, oracle-backed
  (`run_<family>_packet_with_oracle_capture`), and dispatch
  (`run_differential_test`).
- **Python oracles** for every domain: `scipy_{linalg,optimize,special,
  stats,signal,fft,sparse,spatial,interpolate,ndimage,integrate,io,cluster,
  constants,arrayapi}_oracle.py` — 15 oracle scripts wrapping reference
  implementations.
- **Artifact governance**: `parity_report.json`, `decode_proof.json`, and
  RaptorQ systematic-encoding sidecars emitted per packet; writer
  serialized via a process-global mutex
  ([frankenscipy-prngc](https://github.com/Dicklesworthstone/frankenscipy/commit/8d3f64fe)).
- **Packet coverage**: artifact directories exist for `FSCI-P2C-001`
  through `FSCI-P2C-018` plus the legacy `P2C-001` through `P2C-016`
  trees; over **767 integration test files** under
  `crates/fsci-conformance/tests/`.

### Workspace hygiene (Mar–May 2026)

- **Warning-free across build, test, fuzz, doc** as of 2026-05-16
  ([frankenscipy-ql8pu](https://github.com/Dicklesworthstone/frankenscipy/commit/bebe414e),
  [frankenscipy-iznn6](https://github.com/Dicklesworthstone/frankenscipy/commit/b0d33ffe),
  [frankenscipy-h3hnk](https://github.com/Dicklesworthstone/frankenscipy/commit/18e458d4),
  [frankenscipy-cgjh3](https://github.com/Dicklesworthstone/frankenscipy/commit/269024f0),
  [frankenscipy-fhh87](https://github.com/Dicklesworthstone/frankenscipy/commit/b50ffcc5),
  [frankenscipy-xjan0](https://github.com/Dicklesworthstone/frankenscipy/commit/10f9f0f0),
  [frankenscipy-zdkmb](https://github.com/Dicklesworthstone/frankenscipy/commit/2439e45c),
  [frankenscipy-uu2hd](https://github.com/Dicklesworthstone/frankenscipy/commit/cdc22420),
  [frankenscipy-zk3q8](https://github.com/Dicklesworthstone/frankenscipy/commit/88becfd1)).
- **Clippy sweeps**: `excessive_precision`
  ([frankenscipy-kgt26](https://github.com/Dicklesworthstone/frankenscipy/commit/b3d8bfe5), 40 literals)
  and `collapsible_if`
  ([frankenscipy-snlpq](https://github.com/Dicklesworthstone/frankenscipy/commit/297d7243), 151 files)
  applied workspace-wide.
- **Doc comment math wrap**: bracket-indexed math (`x[k]`, `[a,b]`,
  `[[a,b],[c,d]]`, `[x]⁺`) and angle-bracketed generics/placeholders
  (`Vec<Vec<f64>>`, `<path>`, `<file>`) wrapped in backticks across
  `fsci-stats`, `fsci-signal`, `fsci-constants`, and `fsci-fft` to
  silence rustdoc.

---

## Linear Algebra (`fsci-linalg`)

Landed 2026-02-13. Core dense linear algebra with the Condition-Aware Solver Portfolio (CASP) that drives the project's identity.

### Decompositions and solvers

- LU, QR, Cholesky, SVD, eigendecomposition, and least-squares solvers at initial commit.
  ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))
- CASP solver portfolio with conformal calibration for adaptive solver selection.
  ([c129019](https://github.com/Dicklesworthstone/frankenscipy/commit/c12901945d5ab9ee8313ddd9c1567a6cb374cdad))
- `lstsq` driver dispatch with CASP-aware algorithm selection and differential conformance harness.
  ([9b921bd](https://github.com/Dicklesworthstone/frankenscipy/commit/9b921bd69c71748e24d8c9819964e7e1c744d5f7))
- LDL decomposition.
  ([8c20565](https://github.com/Dicklesworthstone/frankenscipy/commit/8c20565d76684f4ff0711e23e9b33b19c88341fb))
- Schur and Hessenberg decompositions; sparse matrix construction helpers.
  ([d5c7dff](https://github.com/Dicklesworthstone/frankenscipy/commit/d5c7dff39c3805c9dc971deba08fffb6ef5f72bf))

### Matrix functions

- Matrix exponential (`expm`) via Pade approximation.
  ([32d737c](https://github.com/Dicklesworthstone/frankenscipy/commit/32d737c4890a1879305f90451012f3585201861e))
- Matrix square root (`sqrtm`), matrix logarithm (`logm`), general matrix function (`funm`).
  ([23c5ff3](https://github.com/Dicklesworthstone/frankenscipy/commit/23c5ff3e19a15fd7f88c5be85fd7a895b1c60a6c))
- Fix Sylvester equation solver; validate `arange` inputs in Array API.
  ([52d0818](https://github.com/Dicklesworthstone/frankenscipy/commit/52d081846f940cb940067a8d096f80d562a93899))

### Solver portfolio improvements

- Refactor solver portfolio: backward error tracking, numerical stability improvements, CASP calibration refinements.
  ([a83ed1a](https://github.com/Dicklesworthstone/frankenscipy/commit/a83ed1a6f4e723a248cec7361bf8f46b6f4730fd))
- Fix `logm` Parlett recurrence denominator, improve simplex pivot selection.
  ([93fb998](https://github.com/Dicklesworthstone/frankenscipy/commit/93fb998d3e6e241461ecc63926a3188c82fe9700))
- Fix `logm` Parlett recurrence (second pass) and apply rustfmt.
  ([5c7b400](https://github.com/Dicklesworthstone/frankenscipy/commit/5c7b400a9ddcc78354e37186a9a8a446f5592702))
- Linalg improvements and parity report updates.
  ([359ab72](https://github.com/Dicklesworthstone/frankenscipy/commit/359ab725a12bcd4dadc8398c3087f8a3102a88e1))

### Benchmarks

- Criterion benchmark harness for linear algebra operations.
  ([0a22fb4](https://github.com/Dicklesworthstone/frankenscipy/commit/0a22fb41d5585d0eb72c77caf58087474f8b3852))

---

## Sparse Matrices (`fsci-sparse`)

Scaffolded 2026-02-13; expanded significantly through 2026-03-21.

### Matrix formats and arithmetic

- CSR/CSC/COO construction, arithmetic, format conversion.
  ([a870010](https://github.com/Dicklesworthstone/frankenscipy/commit/a87001061d76b849ac84fd530e84449b27d01921))
- Comprehensive unit and property-based test coverage.
  ([22a79cd](https://github.com/Dicklesworthstone/frankenscipy/commit/22a79cdeef6a61d356d912a20b430c998b8c2cad))

### Iterative solvers

- Expand sparse solver algorithms (CG, BiCGSTAB).
  ([5730fd5](https://github.com/Dicklesworthstone/frankenscipy/commit/5730fd5804ea72e6caf90804e7197fea14acecfe))
- ILU(0) preconditioner.
  ([8abf432](https://github.com/Dicklesworthstone/frankenscipy/commit/8abf432f043f59d28306edec97038cf188d51908))
- Preconditioned CG.
  ([7a26704](https://github.com/Dicklesworthstone/frankenscipy/commit/7a26704bda817efd56d73973ee84bff55feea4b6))
- `spsolve_triangular` for triangular sparse systems.
  ([79b6092](https://github.com/Dicklesworthstone/frankenscipy/commit/79b6092ca696bfd185cb5943cc22260753df00ea))
- GMRES and iterative refinement solvers.
  ([e070b0e](https://github.com/Dicklesworthstone/frankenscipy/commit/e070b0ec22e506acb1ca33ea2b5c3eafc2e018e2))

### Eigensolvers

- Sparse `eigsh` solver (implicitly restarted Lanczos).
  ([71317bd](https://github.com/Dicklesworthstone/frankenscipy/commit/71317bd82cd58eaf7e7c092b7b118296768c3f20))

### Graph algorithms

- Bellman-Ford shortest-path solver.
  ([adb66db](https://github.com/Dicklesworthstone/frankenscipy/commit/adb66db7a32181cb45e599f09b13232f796a26b7))
- BFS and DFS graph traversal on sparse adjacency matrices.
  ([d08a4f7](https://github.com/Dicklesworthstone/frankenscipy/commit/d08a4f798fe23b9f63c4e577ddbfaebc058458ab))

---

## Integration (`fsci-integrate`)

Landed 2026-02-13 with basic IVP infrastructure; expanded through 2026-03-21.

### Initial value problems (IVP)

- Runge-Kutta integration API (RK23, RK45).
  ([5730fd5](https://github.com/Dicklesworthstone/frankenscipy/commit/5730fd5804ea72e6caf90804e7197fea14acecfe))
- DOP853 Butcher tableau.
  ([8abf432](https://github.com/Dicklesworthstone/frankenscipy/commit/8abf432f043f59d28306edec97038cf188d51908))
- BDF stiff solver.
  ([8c20565](https://github.com/Dicklesworthstone/frankenscipy/commit/8c20565d76684f4ff0711e23e9b33b19c88341fb))
- Wire Radau and BDF into `solve_ivp` dispatch.
  ([0a02d09](https://github.com/Dicklesworthstone/frankenscipy/commit/0a02d091594d12fe20d998482530abb852402328))
- `odeint` convenience wrapper.
  ([79b6092](https://github.com/Dicklesworthstone/frankenscipy/commit/79b6092ca696bfd185cb5943cc22260753df00ea))
- Dense output and step-size control refinements.
  ([f78ada6](https://github.com/Dicklesworthstone/frankenscipy/commit/f78ada6f2596589e25cbacbb40ef41c3591f24e6))
- `IvpSolver` trait and Hermite interpolation variant.
  ([2b6b211](https://github.com/Dicklesworthstone/frankenscipy/commit/2b6b2114028adab9f2dc4ed99bbced00c37f1ce3))

### ODE event handling

- ODE event detection with root-finding on dense output.
  ([60c5930](https://github.com/Dicklesworthstone/frankenscipy/commit/60c59301358783bd0c4d6aed6dabd30344685632))
- Major overhaul: terminal events, direction detection, dense output interpolation.
  ([3fc730e](https://github.com/Dicklesworthstone/frankenscipy/commit/3fc730e606529c4259f21522743b5c66cb1af8bb))

### Boundary value problems (BVP)

- `solve_bvp` boundary value problem solver.
  ([447545e](https://github.com/Dicklesworthstone/frankenscipy/commit/447545ebcb0deb4bd61aa535f93297c222dfb1aa))
- Correct not-a-knot spline solver and scale BVP finite differences.
  ([132fb76](https://github.com/Dicklesworthstone/frankenscipy/commit/132fb7689633232bb0d2fad99b5e6a427b31ab36))

### Quadrature

- Adaptive Gauss-Kronrod quadrature module.
  ([85d67a6](https://github.com/Dicklesworthstone/frankenscipy/commit/85d67a695442c36a78aec2d2657e9c0f7abf0380))
- Additional quadrature rules.
  ([8c20565](https://github.com/Dicklesworthstone/frankenscipy/commit/8c20565d76684f4ff0711e23e9b33b19c88341fb))
- `cumulative_trapezoid`.
  ([cdd9049](https://github.com/Dicklesworthstone/frankenscipy/commit/cdd90493839db40074672ecf70e57a27ae870955))
- Rewrite `cumulative_simpson` for correct per-interval output.
  ([8acb62f](https://github.com/Dicklesworthstone/frankenscipy/commit/8acb62f1a266b3239123222d09a2cf2100b8c38a))

### Bug fixes

- Correct DOP853 Butcher tableau coefficients.
  ([6d378cb](https://github.com/Dicklesworthstone/frankenscipy/commit/6d378cb6e964fe586f6232d92aa42848ac7704ac))
- Fix BDF efficiency constants.
  ([01eb649](https://github.com/Dicklesworthstone/frankenscipy/commit/01eb64904284921c3a6789c21f376712c7c7e1a0))

### Performance

- Inline RMS norm to eliminate temporary vector allocations in step-size control.
  ([b867518](https://github.com/Dicklesworthstone/frankenscipy/commit/b86751887c7ac8b82a25231d5d1123beff01cb2f))

---

## Interpolation (`fsci-interpolate`)

New crate bootstrapped 2026-03-14.

### Splines

- Cubic spline interpolation at crate bootstrap.
  ([cdd9049](https://github.com/Dicklesworthstone/frankenscipy/commit/cdd90493839db40074672ecf70e57a27ae870955))
- PCHIP (Piecewise Cubic Hermite Interpolating Polynomial).
  ([f99b570](https://github.com/Dicklesworthstone/frankenscipy/commit/f99b5709d168a41b0e754ca1a54962d55150cf0e))
- BSpline and Akima interpolation.
  ([7a1169e](https://github.com/Dicklesworthstone/frankenscipy/commit/7a1169ed185dd17d8804e2fd8b4331dbbcb2a0e3))
- Spline boundary conditions (clamped, not-a-knot, natural).
  ([7a26704](https://github.com/Dicklesworthstone/frankenscipy/commit/7a26704bda817efd56d73973ee84bff55feea4b6))
- Fix Akima slope computation edge cases.
  ([adb66db](https://github.com/Dicklesworthstone/frankenscipy/commit/adb66db7a32181cb45e599f09b13232f796a26b7))

### Scattered data

- `NearestNDInterpolator` and `griddata` for scattered-data interpolation.
  ([eb6279a](https://github.com/Dicklesworthstone/frankenscipy/commit/eb6279af010b266c503a32ece6ea60525d8207d0))

### NaN handling

- NaN-safe interpolation.
  ([346cc46](https://github.com/Dicklesworthstone/frankenscipy/commit/346cc46d8c350dd0e643a1fd6bcb69c8dd442592))

---

## Optimization (`fsci-opt`)

Scaffolded 2026-02-14; core algorithms landed 2026-03-02.

### Minimizers

- BFGS, Conjugate Gradient (Polak-Ribiere+), and Powell minimizers.
  ([bf634ec](https://github.com/Dicklesworthstone/frankenscipy/commit/bf634ecc1e7da33af4806e5bf11d4523b2e2fddf))
- L-BFGS-B bounded optimization.
  ([2344b16](https://github.com/Dicklesworthstone/frankenscipy/commit/2344b162338f882388090ccdc38881ba41093383))
- Nelder-Mead optimizer.
  ([8c20565](https://github.com/Dicklesworthstone/frankenscipy/commit/8c20565d76684f4ff0711e23e9b33b19c88341fb))
- Newton-CG optimizer.
  ([8a47f61](https://github.com/Dicklesworthstone/frankenscipy/commit/8a47f611571b42f574da016f661c0c1cf494e624))
- Expand minimization algorithms (trust-region variants).
  ([d612bd6](https://github.com/Dicklesworthstone/frankenscipy/commit/d612bd6bb8ff4a433cd56aa8af18f3f56c256d8d))
- Enhance Powell direction update strategy.
  ([93fb998](https://github.com/Dicklesworthstone/frankenscipy/commit/93fb998d3e6e241461ecc63926a3188c82fe9700))
- Fix Powell bracketing.
  ([8acb62f](https://github.com/Dicklesworthstone/frankenscipy/commit/8acb62f1a266b3239123222d09a2cf2100b8c38a))

### Root-finders

- `brentq`, `bisect`, and `ridder` root-finders.
  ([bf634ec](https://github.com/Dicklesworthstone/frankenscipy/commit/bf634ecc1e7da33af4806e5bf11d4523b2e2fddf))
- Reject unsupported initial guesses instead of silently selecting Ridder.
  ([93edeca](https://github.com/Dicklesworthstone/frankenscipy/commit/93edeca6032910b9fd273700e382007a04d67776))

### Curve fitting

- `curve_fit` nonlinear least-squares curve fitting.
  ([9ebb9c2](https://github.com/Dicklesworthstone/frankenscipy/commit/9ebb9c2d4aa02532ce93b82f7bb68f9869955dd1))

### Constraint types

- `Bounds`, `LinearConstraint`, `NonlinearConstraint` types for constrained optimization.
  ([65302a6](https://github.com/Dicklesworthstone/frankenscipy/commit/65302a601dac0b7e8a18aa7c81d15f265dfbeb9e))

### Line search

- Line-search, minimize, and root dispatch scaffolding.
  ([8efb237](https://github.com/Dicklesworthstone/frankenscipy/commit/8efb237020460e5ab0e297fab490ee790c67027d))
- Expand quadrature, sparse linalg, and line search algorithms.
  ([a9010d8](https://github.com/Dicklesworthstone/frankenscipy/commit/a9010d8b657cde4196c8a8351ce21367878425c3))

### Bug fixes

- Correct Newton-CG Jacobian evaluation count.
  ([6e9e2dd](https://github.com/Dicklesworthstone/frankenscipy/commit/6e9e2dd6689df6c8c4a02b49ac18b44bdd681df3))
- Fix numerical stability in optimizer internals.
  ([d8180d9](https://github.com/Dicklesworthstone/frankenscipy/commit/d8180d9d5eb5c458f43fe80b70f0761a47f58908))
- Remove L-BFGS-B dead code.
  ([01eb649](https://github.com/Dicklesworthstone/frankenscipy/commit/01eb64904284921c3a6789c21f376712c7c7e1a0))
- Correct 5 bugs in filter conversions and constraint types.
  ([a03f80d](https://github.com/Dicklesworthstone/frankenscipy/commit/a03f80dcc998f0c0013c321095d23846e85c6393))

### Tests

- Comprehensive minimizer and root-finder test suites with proptest.
  ([be93eab](https://github.com/Dicklesworthstone/frankenscipy/commit/be93eabe6e98d462e43b24c07d227f729b318293))

---

## FFT (`fsci-fft`)

Scaffolded 2026-02-25; core algorithms landed 2026-03-14.

### Core transforms

- Scaffold contract-first FFT module with transforms, plan cache, and helpers.
  ([e490d08](https://github.com/Dicklesworthstone/frankenscipy/commit/e490d083f3eaf96582bd906caa5158277e47689f))
- Cooley-Tukey radix-2 FFT and Bluestein's algorithm for arbitrary lengths.
  ([66a57b0](https://github.com/Dicklesworthstone/frankenscipy/commit/66a57b003711e8f77d47d3987c66bd0fdf8f90bc))
- DCT and IDCT transforms.
  ([8a47f61](https://github.com/Dicklesworthstone/frankenscipy/commit/8a47f611571b42f574da016f661c0c1cf494e624))
- DCT transform variants (DCT-II, DCT-III, DCT-IV).
  ([d7ac09a](https://github.com/Dicklesworthstone/frankenscipy/commit/d7ac09a9bdec6f8bb0d0d0bde8c04fcdf5b2dd0b))

### Multi-dimensional transforms

- N-dimensional real FFT transforms (`rfftn`, `irfftn`) with full normalization mode support.
  ([1256e63](https://github.com/Dicklesworthstone/frankenscipy/commit/1256e63003a5ff05444d15089c2ee4acb89ec09b))

### Analytic signal

- Hilbert transform.
  ([79b6092](https://github.com/Dicklesworthstone/frankenscipy/commit/79b6092ca696bfd185cb5943cc22260753df00ea))

### Performance

- Specialized real FFT for power-of-2 inputs.
  ([ac1f717](https://github.com/Dicklesworthstone/frankenscipy/commit/ac1f717ef96efaa7b69806a5e7b9d8f1ab715202))

### Bug fixes

- Fix Bluestein DFT sign convention.
  ([01eb649](https://github.com/Dicklesworthstone/frankenscipy/commit/01eb64904284921c3a6789c21f376712c7c7e1a0))
- Correct Hilbert transform step function for odd-length inputs.
  ([e5b3f0d](https://github.com/Dicklesworthstone/frankenscipy/commit/e5b3f0d0b15bfd40ba24c88355c2c524532e99e6))
- FFT scaling fixes across forward/inverse transforms.
  ([60c5930](https://github.com/Dicklesworthstone/frankenscipy/commit/60c59301358783bd0c4d6aed6dabd30344685632))
- Numerical corrections across FFT phase/magnitude handling.
  ([09c901c](https://github.com/Dicklesworthstone/frankenscipy/commit/09c901cdeebfa435b389a37b88008fcdfb9f5518))

---

## Signal Processing (`fsci-signal`)

New crate bootstrapped 2026-03-15.

### Filtering

- Signal processing module with filtering and spectral analysis (+462 lines).
  ([e132d4c](https://github.com/Dicklesworthstone/frankenscipy/commit/e132d4cc0394c85152dfdaeb08cda457b25b406c))
- Convolution and window functions (Hann, Hamming, Blackman, Kaiser, etc.).
  ([937daa3](https://github.com/Dicklesworthstone/frankenscipy/commit/937daa3b16611c8eb02e2e05eda7865d20ccbb43))
- `lfilter_zi` and `filtfilt` steady-state initialization, window parameter threading, new window functions.
  ([5a9f78a](https://github.com/Dicklesworthstone/frankenscipy/commit/5a9f78ab51cab8b88801c740a981e3c2ec7d400c))

### SOS (second-order sections)

- `sosfilt`, `sosfiltfilt`, `sosfilt_zi`.
  ([b2815a7](https://github.com/Dicklesworthstone/frankenscipy/commit/b2815a71b44839cde7223b2094f762fb6c793828))

### Filter design

- FIR filter design (`firwin`, `firwin2`, `remez`).
  ([7a1169e](https://github.com/Dicklesworthstone/frankenscipy/commit/7a1169ed185dd17d8804e2fd8b4331dbbcb2a0e3))
- IIR filter families: Butterworth, Chebyshev I/II, Bessel.
  ([346cc46](https://github.com/Dicklesworthstone/frankenscipy/commit/346cc46d8c350dd0e643a1fd6bcb69c8dd442592))
- Elliptic (Cauer) IIR filter design.
  ([e070b0e](https://github.com/Dicklesworthstone/frankenscipy/commit/e070b0ec22e506acb1ca33ea2b5c3eafc2e018e2))

### Filter representation conversions

- `tf2zpk`, `zpk2tf`, `tf2sos`, `sos2tf`, `zpk2sos`, `sos2zpk`.
  ([fc958ff](https://github.com/Dicklesworthstone/frankenscipy/commit/fc958ff69b8dee7d31bd99b721d8a37e59af5eee))

### Frequency response analysis

- `freqz`, `freqs`, `group_delay`.
  ([935983e](https://github.com/Dicklesworthstone/frankenscipy/commit/935983e1f90fa37996f23b7db0820ab432b6273f))

### Spectral estimation

- Welch's method for power spectral density estimation.
  ([f957c7d](https://github.com/Dicklesworthstone/frankenscipy/commit/f957c7d5d22cdd73034d4b7052deaa9ef1883299))
- Windowed periodogram.
  ([65b3ce2](https://github.com/Dicklesworthstone/frankenscipy/commit/65b3ce2f9520064f6629dcefa1a29314ef007a26))

### Peak detection

- `find_peaks` peak detection.
  ([47b6a99](https://github.com/Dicklesworthstone/frankenscipy/commit/47b6a99e7b9ae9120d38d304a9913c0fbffe20f8))

### Bug fixes

- Fix unreachable early-return path in `tf2zpk` for all-zero numerator.
  ([8bd95b1](https://github.com/Dicklesworthstone/frankenscipy/commit/8bd95b12e64e4bbbfa49602a0d1db3301215b058))
- Clean up messy derivation comments in `group_delay`.
  ([f2325ad](https://github.com/Dicklesworthstone/frankenscipy/commit/f2325ad84d276b78ea01cf9e49bab0d8f147086b))
- Fix numerical stability in filter coefficient computation.
  ([d8180d9](https://github.com/Dicklesworthstone/frankenscipy/commit/d8180d9d5eb5c458f43fe80b70f0761a47f58908))
- Correct 5 bugs in filter conversions.
  ([a03f80d](https://github.com/Dicklesworthstone/frankenscipy/commit/a03f80dcc998f0c0013c321095d23846e85c6393))

---

## Spatial Algorithms (`fsci-spatial`)

New crate bootstrapped 2026-03-15.

### Nearest-neighbor search

- KDTree for nearest-neighbor queries.
  ([47b6a99](https://github.com/Dicklesworthstone/frankenscipy/commit/47b6a99e7b9ae9120d38d304a9913c0fbffe20f8))

### Distance computation

- `pdist` pairwise distance computation.
  ([f957c7d](https://github.com/Dicklesworthstone/frankenscipy/commit/f957c7d5d22cdd73034d4b7052deaa9ef1883299))

---

## Special Functions (`fsci-special`)

Scaffolded 2026-02-13; contract-first dispatch plans added 2026-03-02; implementations landed 2026-03-03 onward.

### Gamma family

- `gamma`, `lgamma`, `digamma`, `beta`, `betaln`.
  ([d6467d2](https://github.com/Dicklesworthstone/frankenscipy/commit/d6467d2f1fad59d37d06fbbdc2eff1f9d9d3ce87))
- Regularized incomplete gamma function.
  ([c92b075](https://github.com/Dicklesworthstone/frankenscipy/commit/c92b0758de912855c6e67c7c542b3679e228538e))
- Rewrite `gammaln` and add NaN propagation to all gamma convenience functions.
  ([4337552](https://github.com/Dicklesworthstone/frankenscipy/commit/4337552cb263c2e483f36278d96c6ed64823e06c))
- Combinatorial functions.
  ([8c20565](https://github.com/Dicklesworthstone/frankenscipy/commit/8c20565d76684f4ff0711e23e9b33b19c88341fb))

### Error functions

- `erf`, `erfc`, `erfinv`.
  ([d6467d2](https://github.com/Dicklesworthstone/frankenscipy/commit/d6467d2f1fad59d37d06fbbdc2eff1f9d9d3ce87))
- erf API cleanup.
  ([5a9f78a](https://github.com/Dicklesworthstone/frankenscipy/commit/5a9f78ab51cab8b88801c740a981e3c2ec7d400c))

### Bessel functions

- Integer-order Bessel functions: J0, J1, Jn, Y0, Y1, Yn.
  ([c92b075](https://github.com/Dicklesworthstone/frankenscipy/commit/c92b0758de912855c6e67c7c542b3679e228538e))
- Improve Bessel function accuracy and reorganize imports.
  ([3177df2](https://github.com/Dicklesworthstone/frankenscipy/commit/3177df2748f2011390ff30309f77b4abe403c0dd))

### Airy functions

- Airy functions (`airy`, `ai`, `bi`).
  ([8c20565](https://github.com/Dicklesworthstone/frankenscipy/commit/8c20565d76684f4ff0711e23e9b33b19c88341fb))
- Fix Airy function phase computation.
  ([01eb649](https://github.com/Dicklesworthstone/frankenscipy/commit/01eb64904284921c3a6789c21f376712c7c7e1a0))

### Hypergeometric functions

- `hyp1f1` and `hyp2f1` series evaluation.
  ([32d737c](https://github.com/Dicklesworthstone/frankenscipy/commit/32d737c4890a1879305f90451012f3585201861e))

### Elliptic functions

- Complete elliptic integrals (`ellipk`, `ellipe`) and Jacobi elliptic functions (`ellipj`).
  ([9ebb9c2](https://github.com/Dicklesworthstone/frankenscipy/commit/9ebb9c2d4aa02532ce93b82f7bb68f9869955dd1))

### Zeta function

- Riemann zeta function.
  ([f480b75](https://github.com/Dicklesworthstone/frankenscipy/commit/f480b752d6c70985a9fce1f0c97337f664be4047))

### Orthogonal polynomials

- Legendre, Hermite, Laguerre, Chebyshev, Jacobi polynomial evaluation.
  ([0210ac2](https://github.com/Dicklesworthstone/frankenscipy/commit/0210ac29f792a1fec599bc3370eb4bb4b6100a2a))

### NaN propagation

- NaN propagation for entropy functions.
  ([1614362](https://github.com/Dicklesworthstone/frankenscipy/commit/1614362889cc570c255b6d9e063a8398c1261c77))
- NaN propagation overhaul for all convenience functions.
  ([4337552](https://github.com/Dicklesworthstone/frankenscipy/commit/4337552cb263c2e483f36278d96c6ed64823e06c))

---

## Statistics (`fsci-stats`)

New crate bootstrapped 2026-03-14.

### Continuous distributions

- Normal, Uniform, Chi-Squared, Student-t at crate bootstrap.
  ([b140aeb](https://github.com/Dicklesworthstone/frankenscipy/commit/b140aeb14acd169421e412b6245067496fa82383))
- Exponential distribution.
  ([6d378cb](https://github.com/Dicklesworthstone/frankenscipy/commit/6d378cb6e964fe586f6232d92aa42848ac7704ac))
- Gamma and Poisson distributions.
  ([937daa3](https://github.com/Dicklesworthstone/frankenscipy/commit/937daa3b16611c8eb02e2e05eda7865d20ccbb43))
- Weibull and Lognormal distributions.
  ([47b6a99](https://github.com/Dicklesworthstone/frankenscipy/commit/47b6a99e7b9ae9120d38d304a9913c0fbffe20f8))
- F and Beta distributions.
  ([8a47f61](https://github.com/Dicklesworthstone/frankenscipy/commit/8a47f611571b42f574da016f661c0c1cf494e624))
- Trait-level `ppf` (percent point function) for all distributions.
  ([f99b570](https://github.com/Dicklesworthstone/frankenscipy/commit/f99b5709d168a41b0e754ca1a54962d55150cf0e))
- Survival function (`sf`) for Normal distribution.
  ([0b83dae](https://github.com/Dicklesworthstone/frankenscipy/commit/0b83daea069f06295cacb3fea6c9ee05170ab957))

### Discrete distributions

- Binomial, Bernoulli, Geometric, NegativeBinomial, Hypergeometric.
  ([c4568b0](https://github.com/Dicklesworthstone/frankenscipy/commit/c4568b01a83cd57324e8b2aac952079c5d06a2af))
- Fix two bugs in Hypergeometric distribution (PMF normalization, support range).
  ([aa3283b](https://github.com/Dicklesworthstone/frankenscipy/commit/aa3283b6ed35cecc92ff443719ecc69480b83485))

### Hypothesis testing

- t-test, chi-squared tests.
  ([42abbcc](https://github.com/Dicklesworthstone/frankenscipy/commit/42abbcc5d48cac81b0ff19b9c2a2b76a75515dbf))
- Non-parametric and ANOVA tests: `f_oneway`, `mannwhitneyu`, `wilcoxon`, `kruskal`, `ranksums`.
  ([5b48848](https://github.com/Dicklesworthstone/frankenscipy/commit/5b488482dc331a188f108d0ff677fe35c6fac15e))
- Goodness-of-fit tests (Kolmogorov-Smirnov, chi-squared, Shapiro-Wilk).
  ([7a1169e](https://github.com/Dicklesworthstone/frankenscipy/commit/7a1169ed185dd17d8804e2fd8b4331dbbcb2a0e3))

### Descriptive statistics and regression

- Descriptive statistics, correlation, and regression functions (+488 lines).
  ([004a3e9](https://github.com/Dicklesworthstone/frankenscipy/commit/004a3e90926522c6b1d523c8957e403804ac7fe8))
- `linregress` linear regression.
  ([f957c7d](https://github.com/Dicklesworthstone/frankenscipy/commit/f957c7d5d22cdd73034d4b7052deaa9ef1883299))
- Summary statistics and special-function convenience wrappers.
  ([23c5ff3](https://github.com/Dicklesworthstone/frankenscipy/commit/23c5ff3e19a15fd7f88c5be85fd7a895b1c60a6c))
- New statistical routines (entropy, additional edge-case coverage).
  ([1614362](https://github.com/Dicklesworthstone/frankenscipy/commit/1614362889cc570c255b6d9e063a8398c1261c77))

---

## Array API (`fsci-arrayapi`)

Scaffolded 2026-03-02; implemented 2026-03-03.

### Core backend

- Scaffold contract-first Array API foundation crate with module structure and type stubs.
  ([8e773d3](https://github.com/Dicklesworthstone/frankenscipy/commit/8e773d37b60c79536db72ed6283db5b0947ec779))
- `CoreArrayBackend` with broadcast, indexing, reduction, and type promotion.
  ([1b5700e](https://github.com/Dicklesworthstone/frankenscipy/commit/1b5700e83014c3bb809c0ae1137342d3a43f34e9))
- Validate `arange` inputs.
  ([52d0818](https://github.com/Dicklesworthstone/frankenscipy/commit/52d081846f940cb940067a8d096f80d562a93899))

### Performance

- Replace per-element unravel/ravel with incremental coordinate advancement in broadcast.
  ([2838ba6](https://github.com/Dicklesworthstone/frankenscipy/commit/2838ba6ae61cbec677c17700fd76fce002256b2c))

### Tests and benchmarks

- Comprehensive unit tests and proptest suites for all Array API modules.
  ([a2eabd2](https://github.com/Dicklesworthstone/frankenscipy/commit/a2eabd2e75885954948f02173aa40fee6e735bde))
- Criterion benchmark suite for core Array API operations.
  ([274f0ec](https://github.com/Dicklesworthstone/frankenscipy/commit/274f0ec8f4390d2545bbfc7e2e9044939e13aee6))

---

## Conformance Infrastructure (`fsci-conformance`)

Landed 2026-02-13 with FSCI-P2C-001 and FSCI-P2C-002; expanded continuously.

### Conformance packets

| Packet ID | Domain | Introduced | Key commit |
|---|---|---|---|
| FSCI-P2C-001 | Tolerance validation | 2026-02-13 | [55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797) |
| FSCI-P2C-002 | Dense linear algebra | 2026-02-13 | [55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797) |
| FSCI-P2C-003 | Optimization | 2026-03-03 | [43bb37e](https://github.com/Dicklesworthstone/frankenscipy/commit/43bb37e4859dc1c560e764bc8c21657bd2493a7d) |
| FSCI-P2C-004 | Sparse operations | 2026-03-13 | [72845e3](https://github.com/Dicklesworthstone/frankenscipy/commit/72845e30f09671ea8d104fa2c37eb358dbc6ce86) |
| FSCI-P2C-005 | FFT core | 2026-03-04 | [89a2f5c](https://github.com/Dicklesworthstone/frankenscipy/commit/89a2f5cc35837fe31ec68968cd5b21d593d1815e) |
| FSCI-P2C-006 | Special functions | 2026-03-03 | [1b5700e](https://github.com/Dicklesworthstone/frankenscipy/commit/1b5700e83014c3bb809c0ae1137342d3a43f34e9) |
| FSCI-P2C-007 | Array API | 2026-03-03 | [4f539b6](https://github.com/Dicklesworthstone/frankenscipy/commit/4f539b67251f69123f319f5ef0f7d1bcfd48d7ca) |
| FSCI-P2C-008 | Runtime CASP | 2026-03-13 | [72845e3](https://github.com/Dicklesworthstone/frankenscipy/commit/72845e30f09671ea8d104fa2c37eb358dbc6ce86) |

### Harness and infrastructure

- Differential conformance harness with artifact governance.
  ([9b921bd](https://github.com/Dicklesworthstone/frankenscipy/commit/9b921bd69c71748e24d8c9819964e7e1c744d5f7))
- RaptorQ + decode-proof artifact generation.
  ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))
- Fix RaptorQ sidecar generation to serialize from JSON instead of pre-serialization bytes.
  ([89fc93a](https://github.com/Dicklesworthstone/frankenscipy/commit/89fc93a2981e6ad18da1b81ddb0c298428f34f0b))
- Schema validation tests and runtime property tests.
  ([e6666dd](https://github.com/Dicklesworthstone/frankenscipy/commit/e6666dd05c019d74c74f84d16848e5b2f83531f4))

### E2E test suites

- E2E linear algebra conformance test suite.
  ([9ade3fb](https://github.com/Dicklesworthstone/frankenscipy/commit/9ade3fbb71a7879070cfbbdc2eda8799d41bd459))
- E2E scenario tests for FFT backend routing (FSCI-P2C-005).
  ([89a2f5c](https://github.com/Dicklesworthstone/frankenscipy/commit/89a2f5cc35837fe31ec68968cd5b21d593d1815e))
- E2E and evidence conformance test suites across all subsystems.
  ([0aac03a](https://github.com/Dicklesworthstone/frankenscipy/commit/0aac03a222226def07e8adc5f73d7c053eace2d5))
- P2C-002 evidence/perf/RaptorQ test suites and expanded benchmark coverage.
  ([b7d7614](https://github.com/Dicklesworthstone/frankenscipy/commit/b7d7614c7b9f7d79877129c37415f9a4953624cd))
- IVP solver performance profiling harness (P2C-001-H).
  ([8f09e95](https://github.com/Dicklesworthstone/frankenscipy/commit/8f09e95d99aa70731e302fb1734a001a14d16785))
- FFT differentiation tests and expanded DCT transform coverage.
  ([493b3be](https://github.com/Dicklesworthstone/frankenscipy/commit/493b3bea7200da15bf1bdf4bb0fe5421de3906bf))

### Quality gates and CI

- Conformance quality gates, CI pipeline, benchmarks, and forensic analysis tooling.
  ([f1e61c0](https://github.com/Dicklesworthstone/frankenscipy/commit/f1e61c0b3b71b67dbd0492a1013569762dd251f5))
- Expand E2E test coverage with new benchmarks and IVP integration API tests.
  ([72f8aa1](https://github.com/Dicklesworthstone/frankenscipy/commit/72f8aa1921c3416f59ca8149f9c780d5d0c35fca))
- Update test infrastructure, parity reports, and mutex handling for concurrent conformance runs.
  ([9a1c403](https://github.com/Dicklesworthstone/frankenscipy/commit/9a1c40338712c5c9e2c223e85c00e95ef23a3958))
- Regenerate P2C-001, P2C-002, P2C-007 evidence artifacts with corrected checksums.
  ([b276e59](https://github.com/Dicklesworthstone/frankenscipy/commit/b276e59f0a32dfbea580845758b78d04742c9721))

### Python oracle

- Python oracle capture script for SciPy-vs-Rust comparison.
  ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))

### Interactive dashboard

- `ftui` dashboard binary for artifact navigation.
  ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))

---

## Runtime and CASP (`fsci-runtime`)

Landed 2026-02-13.

- CASP runtime with execution-path tracing and schema validation.
  ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))
- Runtime property tests.
  ([e6666dd](https://github.com/Dicklesworthstone/frankenscipy/commit/e6666dd05c019d74c74f84d16848e5b2f83531f4))
- Expand runtime architecture with execution path tracing documentation.
  ([f78ada6](https://github.com/Dicklesworthstone/frankenscipy/commit/f78ada6f2596589e25cbacbb40ef41c3591f24e6))

---

## Cross-cutting numerical corrections

These commits span multiple modules and fix numerical issues that do not belong to a single domain.

- Improve numerical correctness across FFT, special functions, stats, and optimizer.
  ([1d9133d](https://github.com/Dicklesworthstone/frankenscipy/commit/1d9133d715ede43d9cf8d863fe1ceb9ae41eb531))
- Numerical corrections across FFT, signal, optimizer, and special functions.
  ([09c901c](https://github.com/Dicklesworthstone/frankenscipy/commit/09c901cdeebfa435b389a37b88008fcdfb9f5518))
- Correct 5 bugs found during code review across multiple crates.
  ([3411647](https://github.com/Dicklesworthstone/frankenscipy/commit/3411647f3f82ef05fb9c030fb131623ab72ed60f))
- Apply cargo fmt and resolve clippy warnings across workspace.
  ([335509f](https://github.com/Dicklesworthstone/frankenscipy/commit/335509ff4a3dd8abb7b0d44ab7440cec45dfc86a))
- ODE event handling overhaul, interpolation simplification, and multi-module improvements.
  ([3fc730e](https://github.com/Dicklesworthstone/frankenscipy/commit/3fc730e606529c4259f21522743b5c66cb1af8bb))
- Multi-module expansions across integrate, FFT, signal, sparse, spatial, and stats.
  ([60c5930](https://github.com/Dicklesworthstone/frankenscipy/commit/60c59301358783bd0c4d6aed6dabd30344685632))
- Large cross-module feature drop spanning stats, signal, linalg, optimization, interpolation, spatial, and special.
  ([9026a01](https://github.com/Dicklesworthstone/frankenscipy/commit/9026a01daa0d8936f2afc21b93919ba870136d09))

---

## Project infrastructure and dependencies

### License

- MIT license with OpenAI/Anthropic Rider.
  ([2888129](https://github.com/Dicklesworthstone/frankenscipy/commit/2888129fa7f3fe95183a84d487c06fc999490147))

### Branding

- GitHub social preview image (1280x640).
  ([47b8782](https://github.com/Dicklesworthstone/frankenscipy/commit/47b87822815fefe3a31521ba8eafce08efd3856d))

### Dependency management

- Switch `asupersync` and `ftui` from local path dependencies to crates.io.
  ([b7643af](https://github.com/Dicklesworthstone/frankenscipy/commit/b7643af85e6d317192fe99e7c7662e082d314f55),
   [9c1d6d8](https://github.com/Dicklesworthstone/frankenscipy/commit/9c1d6d805a5665e421fa1c5a171731aa3383d1b4))
- Pin `asupersync` to v0.2.0.
  ([1118492](https://github.com/Dicklesworthstone/frankenscipy/commit/111849231ccfb87a27c55052f415c6b0b310fac8))

### Documentation

- Project charter, comprehensive spec, porting plan, and architecture docs at initial commit.
  ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))
- Add cass (Cross-Agent Session Search) tool reference to AGENTS.md.
  ([c95e977](https://github.com/Dicklesworthstone/frankenscipy/commit/c95e9777607b448a0928aa0e4477b14375d1d1b7))

---

## Statistics

- **Total commits**: 3,331 (as of 2026-05-16, on `main`)
- **Rust source**: ~140,000 lines (`crates/*/src/`) across 19 workspace crates
- **Tests and harnesses**: ~370,000 additional lines under `crates/*/src/bin/`,
  `crates/*/tests/`, and `crates/fsci-conformance/tests/` (~765 integration
  test files in the conformance harness alone)
- **Beads tracked**: 2,404 closed, 59 open as of 2026-05-16
- **First commit**: 2026-02-13 ([55f1ee9](https://github.com/Dicklesworthstone/frankenscipy/commit/55f1ee94577f2b67e6242b93ac459998a47aa797))
- **Crate creation timeline**:
  - 2026-02-13: 9 crates at initial commit (`fsci-linalg`, `fsci-sparse`, `fsci-integrate`, `fsci-opt`, `fsci-fft`, `fsci-special`, `fsci-arrayapi`, `fsci-conformance`, `fsci-runtime`)
  - 2026-03-14: `fsci-interpolate`, `fsci-stats`
  - 2026-03-15: `fsci-signal`, `fsci-spatial`
  - 2026-03-23: `fsci-ndimage`, `fsci-io`
  - 2026-03-24: `fsci-cluster`, `fsci-constants`
  - 2026-05-03: `fsci-odr`, `fsci-datasets`
- **No tagged releases yet** -- workspace version is `0.1.0`
