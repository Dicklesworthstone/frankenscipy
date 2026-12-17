# FrankenSciPy

<div align="center">
  <img src="frankenscipy_illustration.webp" alt="FrankenSciPy — clean-room Rust reimplementation of SciPy with a Condition-Aware Solver Portfolio">
</div>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT%20with%20rider-blue.svg" alt="License: MIT with OpenAI/Anthropic Rider">
  <img src="https://img.shields.io/badge/rust-2024%20edition%20%C2%B7%20nightly-orange.svg" alt="Rust 2024 nightly">
  <img src="https://img.shields.io/badge/unsafe-%23!%5Bforbid(unsafe__code)%5D-brightgreen.svg" alt="No unsafe code">
  <img src="https://img.shields.io/badge/async-asupersync%20(no%20tokio)-purple.svg" alt="asupersync, no tokio">
  <img src="https://img.shields.io/badge/workspace-19%20crates-informational.svg" alt="19 workspace crates">
  <img src="https://img.shields.io/badge/conformance-795%20test%20files-success.svg" alt="795 conformance test files">
</p>

> **FrankenSciPy is a clean-room Rust reimplementation of SciPy's core numerical
> routines with a Condition-Aware Solver Portfolio (CASP) at its center.**
> The dense linear-solve family (`solve_with_casp`, `solve_with_audit`,
> `lstsq_with_casp` and their siblings in `fsci-linalg`) goes through a runtime
> that probes matrix conditioning and structure, picks the solver that minimizes
> expected loss against a hand-set 5×4 decision matrix, falls back on failure,
> and returns a certificate proving the decision was justified. The sparse,
> optimize and special crates carry their own rule-based selectors that record a
> rationale; wiring them onto the same loss-matrix machinery is roadmap work.

---

## TL;DR

### The Problem

SciPy is the bedrock of scientific Python, but the runtime it sits on is showing its age:

- The CPython GIL and Python's object model make it awkward to use as a high-throughput library inside a service, a notebook kernel cluster, or a multi-agent system.
- Most of the numerical kernels are wrapped C, Fortran, or LAPACK (fast in microbenchmarks), but the *Python* glue layer is where memory churn, type-coercion overhead, and packaging headaches actually live.
- Numerical-stability decisions are buried inside per-routine heuristics. There is no first-class way to ask "which algorithm did you pick for this problem instance, and how confident are you that it's the right one?"
- Embedding SciPy in a Rust application, a WebAssembly module, or a memory-constrained edge runtime is a non-starter.

### The Solution

FrankenSciPy reimplements the SciPy surface in idiomatic Rust with three guarantees that the original cannot provide:

1. **Memory- and thread-safety by construction.** `#![forbid(unsafe_code)]` is enforced workspace-wide.
2. **Explicit conditioning-aware algorithm selection.** The dense linear-solve family (`solve`, `inv`, `lstsq`, `pinv`) routes through a persistent thread-local CASP `SolverPortfolio` and returns a `SolveCertificate` recording the chosen action, the conditioning evidence that drove the choice, and the expected loss versus alternatives; `solve_with_casp`, `solve_with_audit`, and `lstsq_with_casp` accept a caller-owned `SolverPortfolio` and/or `AuditLedger`.
3. **Differential conformance against the real SciPy.** Most routines have a differential test that runs the same inputs through `scipy.*` in a live Python process and diffs the FrankenSciPy result against it inside the Rust test run.

### Why FrankenSciPy?

| | SciPy | nalgebra / ndarray | argmin / linfa | **FrankenSciPy** |
|---|---|---|---|---|
| Memory safety | C/Fortran kernels | safe Rust | safe Rust | **`#![forbid(unsafe_code)]`** workspace-wide |
| Async runtime | N/A (Python) | N/A | tokio-leaning | **none in the API** (synchronous kernels; no tokio anywhere in the tree) |
| Surface area | 1,555<!-- fact:census_scipy --> callable symbols (1,538<!-- fact:census_applicable --> applicable) | low-level only | optimization or ML focus | **1,531<!-- fact:census_real --> real (99.5%) / 1,498<!-- fact:census_declared --> declared (97.4%) / 904<!-- fact:census_compared --> compared (58.8%) across 33<!-- fact:census_modules --> SciPy modules** (see [`PARITY-COVERAGE.md`](docs/planning/PARITY-COVERAGE.md)) |
| Algorithm selection | hand-rolled per routine | manual | manual | **CASP runtime portfolio** with audit trail on dense solve, sparse, opt, ODE, and hypergeometric families |
| Conformance against SciPy | self-checking | none | partial | **782<!-- fact:diff_files --> differential test files**, most of which drive a live SciPy interpreter at test time |
| Distribution moments | partial closed-forms | none | none | **95+ continuous, 10+ discrete, explicit `skewness`/`kurtosis`/`entropy`** |
| Numerical-stability contract | implicit | implicit | implicit | **Stability outranks speed; tolerance contracts cannot be weakened** |
| Artifact durability | none | none | none | **RaptorQ systematic encoding for conformance/benchmark/reproducibility bundles** |
| Decision audit | none | none | none | **Per-call audit ledger** (action, posterior, expected loss, backward error) |

---

## Condition-Aware Solver Portfolio (CASP)

CASP is the design feature that separates this project from a generic numerical Rust library.

For a linear solve, CASP:

1. **Probes** the matrix for evidence: reciprocal condition number `rcond` and structural form (general / diagonal / triangular / symmetric).
2. **Computes** a posterior over four condition states (`WellConditioned`, `ModerateCondition`, `IllConditioned`, `NearSingular`): a piecewise-linear prior in `log10(rcond)` (see **CASP: The Decision Surface** below), updated per decade of `rcond` by the outcomes the portfolio has recorded. The same outcomes give each action a failure rate per decade: once an action has recorded attempts there, the Beta posterior of its failure rate replaces the calibrated failure term of its loss. At rcond 1e-3, for example, LU gives way to QR after four recorded LU failures and comes back after one recorded success.
3. **Minimizes expected loss** over six solver actions against a 6×4 loss matrix measured by `cargo run --release -p fsci-linalg --bin casp_calibrate`. The binary writes the generated constants `crates/fsci-runtime/src/calibrated_losses.rs` and the report `artifacts/casp-calibration-solver.json`, and a test holds the two to each other.
   - The corpus is seeded and deterministic: 324 matrices at n = 8, 32 and 128. It covers Higham's `randsvd` at κ = 1e0..1e16, exactly singular matrices, Hilbert, Lotkin, Kahan, Wilkinson's pivot-growth matrix, graded matrices, and diagonal, triangular and symmetric instances.
   - An action fails a matrix where the portfolio would fall back: an error, a non-finite answer, or a backward error above `ATTEMPT_BACKWARD_ERROR_TOL`.
   - `loss(a, s) = cost(a) + E[recovery cost of a failure of a | s]`. `cost` is leading-order flops relative to LU, and a failure costs the cheapest action that succeeds on that matrix.
   - Measured, LU fails only where pivot growth defeats it, as on Wilkinson's matrix at n = 128. So LU has the least expected loss in every state, as SciPy's `gesv` does.
   - QR (twice LU's flops) is the fallback when LU's backward error fails.
   - The SVD fallback refuses a square system whose numerical rank is short (its rank cutoff): about a quarter of the ill-conditioned matrices and most near-singular ones. So it comes last. On the corpus it never rescues a solve that LU and QR could not; whether to keep it is `frankenscipy-qmgrm`.
   - The hand-set matrix this replaced sent moderate conditioning to QR and ill conditioning to the SVD.

4. **Returns a certificate** (`SolveCertificate`) with the chosen action, the `rcond` estimate, the structural evidence, the state weights, the expected loss of each action and a fallback flag, and records the decision in the portfolio's evidence ledger.
5. **Falls back** if the chosen solver returns an error or a backward error above `ATTEMPT_BACKWARD_ERROR_TOL`: the remaining actions are re-ranked under the updated posterior and tried in that order. A conformal-style drift counter over recent backward errors (threshold 1e-8) and an anytime-valid Waudby-Smith & Ramdas betting martingale (`EProcessMonitor` inside `PolicyController`) can override the choice to `SVDFallback`.

Three other crates ship rule-based selectors that share the CASP name but not its machinery: `fsci_sparse::select_casp_iterative_solver` (CG / MINRES / LGMRES / BiCGSTAB / QMR / GMRES / LSQR / LSMR from symmetry, diagonal dominance, density and matvec cost), `fsci_opt::select_minimize_method` (constraint and gradient availability, dimension, scaling), and `fsci_special::select_hypergeometric_branch` (series / transformation / connection-formula branches for `0F1`, `1F1`, `2F1`). Each returns a decision with a written rationale; none consults a loss matrix. Separately, `fsci-runtime` has opt-in expected-loss portfolios for those domains — `SparseSolverPortfolio` (`spsolve_with_casp`, `spsolve_with_casp_and_audit`), `OptSolverPortfolio` (`minimize_with_casp_portfolio`, `minimize_with_casp_portfolio_and_audit`), `OdeSolverPortfolio` (`solve_ivp_with_casp_portfolio`, `solve_ivp_with_casp_portfolio_and_audit`) and `HyperSolverPortfolio` (`select_hypergeometric_branch_with_casp`, `select_hypergeometric_branch_with_casp_and_audit`) — with audited entry points emitting `AuditLedger` records; the default entry points (`spsolve`, `minimize`, `solve_ivp`, `hyp2f1`) do not use them.

**Stability outranks speed.** Tolerance contracts on scoped V1 routines are guarded by the conformance harness. No optimization may weaken them.

---

## Workspace at a Glance

FrankenSciPy is a Cargo workspace of **19<!-- fact:crates --> crates** spanning ~753,000<!-- fact:total_src_lines --> lines under `crates/*/src` (implementation plus the inline `#[cfg(test)]` suites, which are the bulk of the larger crates; 11,458<!-- fact:all_tests --> `#[test]` functions in all, 8,856<!-- fact:inline_tests --> of them inline), plus 848<!-- fact:conf_test_files --> conformance integration-test files and the fixture tree in `fsci-conformance`. The line counts below are `wc -l` over each crate's `src/`, verified in CI by `scripts/readme_facts.py --check`.

| Crate | Lines | Surface |
|---|---|---|
| [`fsci-linalg`](crates/fsci-linalg/) | ~72,600<!-- fact:src_lines_fsci_linalg --> | Dense and structured linear algebra; CASP solver selection; LU / QR / Cholesky / SVD / LDL / Schur / Hessenberg / QZ; `expm`, `logm`, `sqrtm`, `funm`, `signm`; Sylvester, Lyapunov, continuous and discrete Riccati; banded specialists; subspace and polar decompositions; **complex128** (`fsci_linalg::complex`): solve / lu / lu_factor / det / inv / cholesky / qr / hessenberg / schur / eig / eigvals / eigh / svd / lstsq / pinv / norm / expm / sqrtm / logm on complex matrices, and `logm_real` / `sqrtm_real` returning SciPy's complex result for a real matrix with a negative eigenvalue |
| [`fsci-sparse`](crates/fsci-sparse/) | ~91,200<!-- fact:src_lines_fsci_sparse --> | CSR/CSC/COO/BSR/DIA/DOK/LIL formats; `spsolve`/`splu`/`spilu`; CG, GMRES (Arnoldi + Givens with adaptive restart tolerance), LGMRES, BiCG, BiCGSTAB, CGS, QMR, MINRES, LSQR, LSMR (with a rule-based iterative-solver selector); `eigs` via implicitly-restarted Krylov-Schur; `eigsh` via thick-restart Lanczos (Wu & Simon) over `ncv = min(n, max(2k+1, 20))`; `svds`; Dijkstra, Bellman-Ford, MST, BFS/DFS, connected components, PageRank, Reverse Cuthill-McKee, centrality |
| [`fsci-integrate`](crates/fsci-integrate/) | ~50,200<!-- fact:src_lines_fsci_integrate --> | `solve_ivp` (RK23 / RK45 / DOP853 / BDF / Radau / LSODA); `odeint`; `solve_bvp` (collocation, as SciPy); `quad` as QUADPACK (qagse/qagie/qagpe and the weighted qawoe/qawfe/qawse/qawce); `dblquad`, `tplquad`, `nquad`, `cubature`; Romberg; Monte Carlo and QMC quadrature; sample-form rules |
| [`fsci-interpolate`](crates/fsci-interpolate/) | ~28,100<!-- fact:src_lines_fsci_interpolate --> | `interp1d`, `CubicSpline`, `CubicHermiteSpline`, `BSpline`, `Akima`, `PCHIP`; `RegularGridInterpolator`, `griddata`, `interpn`; Krogh, barycentric, polynomial helpers; `make_lsq_spline` for k = 1/3/5 |
| [`fsci-opt`](crates/fsci-opt/) | ~74,200<!-- fact:src_lines_fsci_opt --> | `minimize` methods: Nelder-Mead, BFGS, CG, Powell, L-BFGS-B, Newton-CG, TNC, SLSQP, trust-ncg, dogleg, trust-exact, trust-krylov, trust-constr (SLSQP takes equality/inequality constraints — dicts, `LinearConstraint`, `NonlinearConstraint` — and bounds through `MinimizeOptions`; so does trust-constr, which also takes `LinearConstraint` / `NonlinearConstraint` natively through `trust_constr_full`; COBYLA, the same constraints and bounds, also as `fmin_cobyla`); `root` family: brentq, brenth, ridder, toms748, newton, halley, secant, broyden1/2, anderson, fsolve, lm_root; `curve_fit`, `least_squares` (TRF and Dogbox with bounds, robust losses, parameter scales, analytic CSR Jacobians and grouped sparse finite differences through LSMR; LM; dense analytic Jacobians for all three methods); `lsq_linear_with_options` (bounded linear TRF with dense SVD or sparse/matrix-free LSMR), NNLS, isotonic regression; global: DE, basinhopping, dual annealing, SHGO, PSO, brute; LP/MILP; `linear_sum_assignment` |
| [`fsci-fft`](crates/fsci-fft/) | ~14,200<!-- fact:src_lines_fsci_fft --> | Mixed radix 2/3/4/5/7/11/13/17, direct DFT for primes ≤ 61, Rader and Bluestein for the rest; `rfft`/`irfft`; n-D transforms (`fftn`/`ifftn`/`rfftn`/`irfftn`); DCT/DST I–IV in 1-D, type II in n-D; Hilbert analytic signal; FHT; legacy `scipy.fftpack` pseudo-differential operators (`fftpack::diff`, `tilbert`, `itilbert`, `hilbert`, `ihilbert`, `cs_diff`, `sc_diff`, `ss_diff`, `cc_diff`, `shift`); plan cache keyed by (kind, shape, axes, normalization, real input) |
| [`fsci-signal`](crates/fsci-signal/) | ~41,700<!-- fact:src_lines_fsci_signal --> | Windows (Hann, Hamming, Kaiser, Tukey, Blackman, Taylor, exponential, general-Hamming…); filter design (`butter` / `cheby1` / `cheby2` / `ellip` / `bessel`, ZPK and BA forms, full `lp2{lp,hp,bp,bs}` and `lp2{lp,hp,bp,bs}_zpk` transforms, `bilinear` / `bilinear_zpk`); filter-order helpers `buttord` / `cheb1ord` / `cheb2ord` / `ellipord`; analog prototypes `buttap` and `cheb1ap`; `firwin`, `firls`, `remez`; `lfilter`, `filtfilt`, SOS application; `welch`, `periodogram`, `csd`, `coherence`; `find_peaks` with SciPy's full condition set (height, threshold, distance, prominence, width, wlen, rel_height, plateau_size) and properties; CWT; Daubechies / Morlet / Ricker wavelets; MFCC, mel filterbank, chroma |
| [`fsci-spatial`](crates/fsci-spatial/) | ~20,200<!-- fact:src_lines_fsci_spatial --> | KDTree / cKDTree (`query`, `query_pairs`, `count_neighbors`); `pdist` / `cdist` / `distance_matrix` (Euclidean, Manhattan, Chebyshev, Minkowski, Mahalanobis, Hausdorff, weighted variants); ConvexHull, Delaunay and Voronoi in 2-D; HalfspaceIntersection (full metadata in 2-D) |
| [`fsci-special`](crates/fsci-special/) | ~85,200<!-- fact:src_lines_fsci_special --> | Gamma family (`gamma`, `gammaln`, `digamma`, `polygamma`, `pentagamma`, `factorialk`); beta family; `erf`/`erfc`/`erfinv`; Bessel J/Y/I/K/H1/H2 and spherical variants; Airy + zeros; hypergeometric `0F1`/`1F1`/`2F1` with rule-based branch selection (series, transformations, connection formulas); elliptic `K`/`E`/`J` and the full Carlson family `RC`/`RF`/`RD`/`RJ`/`RG`; zeta; Struve; Dawson; spherical harmonics; orthogonal polynomials (Legendre / Cheby T,U,C,S / Hermite / Laguerre / Jacobi / Gegenbauer + shifted variants); Voigt profile; accurate-near-zero `log1pmx`, `powm1`, `cosm1`; Kelvin functions |
| [`fsci-stats`](crates/fsci-stats/) | ~143,900<!-- fact:src_lines_fsci_stats --> | **95+ continuous and 10+ discrete distributions** with PDF/CDF/SF/PPF and moments (most with `fit` and `mode`; see **Distribution Moment Surface**); t-tests, KS, Shapiro, Mann-Whitney, Wilcoxon, ANOVA, chi-square contingency; Pearson/Spearman/Kendall correlations; linear regression; bootstrap; permutation tests; `gaussian_kde`; Box-Cox; QMC engines (Sobol, Halton, Latin Hypercube) with centered / mixture / wraparound / L2-star discrepancies |
| [`fsci-cluster`](crates/fsci-cluster/) | ~18,400<!-- fact:src_lines_fsci_cluster --> | KMeans + KMeans++ initialization; DBSCAN; hierarchical agglomerative linkage; `dendrogram`; `fcluster`; silhouette / Davies-Bouldin / Calinski-Harabasz indices |
| [`fsci-ndimage`](crates/fsci-ndimage/) | ~32,100<!-- fact:src_lines_fsci_ndimage --> | Uniform / Gaussian / median / minimum / maximum filters; closure-driven `generic_filter`; binary and grayscale morphology (erosion, dilation, opening, closing, hit-or-miss); `label`, `find_objects`; Euclidean distance transform; affine transform, rotate, zoom, shift; Sobel / Prewitt / Laplace edge detectors; histograms and extrema indexed by label |
| [`fsci-io`](crates/fsci-io/) | ~12,700<!-- fact:src_lines_fsci_io --> | MATLAB MAT-files: `loadmat` / `savemat` / `whosmat` / `matfile_version` / `varmats_from_mat` for Level 5 (v6/v7: compressed or not, either byte order; numeric incl. complex, logical and N-D, char, cell, struct, object, sparse, function handles) and Level 4, matching SciPy 1.17.1 on all 111 files of its MAT test corpus (v7.3/HDF5 rejected as SciPy rejects it); Matrix Market `mmread` / `mmwrite` (dense and sparse); WAV PCM and IEEE-float read/write; simplified NetCDF reader; IDL `.sav` reader; Fortran sequential unformatted reader |
| [`fsci-constants`](crates/fsci-constants/) | ~1,700<!-- fact:src_lines_fsci_constants --> | CODATA 2022 physical constants (a subset of SciPy's table); SI prefixes; mathematical constants (`pi`, `e`, `euler_gamma`…); unit conversions |
| [`fsci-odr`](crates/fsci-odr/) | ~5,200<!-- fact:src_lines_fsci_odr --> | Orthogonal Distance Regression: `ODR` driver, `Model`, `Data`, `Output`; weighted, multi-response explicit models and scalar implicit constraints over multidimensional observations; analytic or numerical derivatives, fixed parameters/input coordinates, automatic or user-supplied scaling, and covariance in physical units. Implicit fits use penalty continuation with independent feasibility and stationarity checks. |
| [`fsci-datasets`](crates/fsci-datasets/) | ~670<!-- fact:src_lines_fsci_datasets --> | Deterministic SYNTHETIC stand-ins with SciPy's shapes for `ascent`, `face` (RGB / gray) and `electrocardiogram` (generated patterns, not SciPy's data) |
| [`fsci-runtime`](crates/fsci-runtime/) | ~8,100<!-- fact:src_lines_fsci_runtime --> | The CASP engine: `SolverPortfolio`, `MatrixConditionState`, `StructuralEvidence`, `SolverAction`, `PolicyController`, evidence ledger, conformal calibrator, fail-closed semantics, strict vs hardened modes |
| [`fsci-arrayapi`](crates/fsci-arrayapi/) | ~5,100<!-- fact:src_lines_fsci_arrayapi --> | Reference Array API backend and broadcasting/index specification used by the conformance suite (`fsci-conformance`) |
| [`fsci-conformance`](crates/fsci-conformance/) | ~35,100<!-- fact:src_lines_fsci_conformance --> (lib + 9 bins) + **848<!-- fact:conf_test_files --> test files** | Live-SciPy differential tests (782<!-- fact:diff_files --> `diff_*` files, most with an inline SciPy script); fixture self-check packets; RaptorQ evidence packs; `parity_report.json` and `decode_proof.json` artifacts; 16<!-- fact:oracle_scripts --> Python oracle scripts for packet capture; nine binaries (`conformance_dashboard`, `e2e_orchestrator`, `fixture_regen`, `live_oracle_capture`, `benchmark_gate`, `raptorq_sidecar`, `tolerance_lint`, `adversarial_corpus`, `fuzz_triage`) |

For per-symbol parity assessment see [`docs/planning/FEATURE_PARITY.md`](docs/planning/FEATURE_PARITY.md).

---

## Quick Example

Add the crates you need (published on crates.io at 0.5.2; the examples below use `fsci-runtime` for `RuntimeMode` and `SolverPortfolio`):

```toml
[dependencies]
fsci-runtime    = "0.5"
fsci-linalg     = "0.5"
fsci-stats      = "0.5"
fsci-special    = "0.5"
fsci-integrate  = "0.5"
```

To track `main` instead, use `{ git = "https://github.com/Dicklesworthstone/frankenscipy" }` for each crate.

A condition-aware linear solve with a decision certificate:

```rust
use fsci_linalg::{solve_with_casp, SolveOptions};
use fsci_runtime::{SolverPortfolio, RuntimeMode};

fn main() {
    // 3x3 well-conditioned SPD system
    let a = vec![
        vec![4.0, 1.0, 0.0],
        vec![1.0, 3.0, 1.0],
        vec![0.0, 1.0, 2.0],
    ];
    let b = vec![1.0, 2.0, 3.0];

    // Strict mode; evidence ledger capacity = 64
    let mut portfolio = SolverPortfolio::new(RuntimeMode::Strict, 64);

    let result = solve_with_casp(&a, &b, SolveOptions::default(), &mut portfolio)
        .expect("solve");

    println!("x = {:?}", result.x);
    if let Some(cert) = result.certificate.as_ref() {
        println!("chosen action      = {:?}", cert.action);
        println!("rcond estimate     = {:.3e}", cert.rcond_estimate);
        println!("structural evidence= {:?}", cert.structural_evidence);
        println!("posterior          = {:?}", cert.posterior);
        println!("expected losses    = {:?}", cert.expected_losses);
        println!("chosen exp. loss   = {:.3}", cert.chosen_expected_loss);
        println!("fallback active    = {}", cert.fallback_active);
    }
    println!("evidence ledger size = {}", portfolio.evidence_len());
}
```

Distribution moments, all closed-form or numerically anchored:

```rust
// The moment surface lives on the `ContinuousDistribution` trait, so it must be in scope.
use fsci_stats::{BetaDist, ChiSquared, ContinuousDistribution};

fn main() {
    // Constructors return the distribution directly; invalid params panic
    let beta = BetaDist::new(2.0, 5.0);
    println!("Beta(2,5) entropy   = {:.6}", beta.entropy());
    println!("Beta(2,5) skewness  = {:.6}", beta.skewness());
    println!("Beta(2,5) kurtosis  = {:.6}", beta.kurtosis());

    let chi2 = ChiSquared::new(4.0);
    println!("Chi²(4)  entropy    = {:.6}", chi2.entropy());     // closed-form
    println!("Chi²(4)  PPF(0.95)  = {:.6}", chi2.ppf(0.95));
}
```

A stiff ODE integrated with LSODA (auto-switching nonstiff ↔ BDF):

```rust
use fsci_integrate::{solve_ivp, SolveIvpOptions, SolverKind};

fn main() {
    // Robertson's stiff problem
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
    println!("steps = {}, final y = {:?}", sol.t.len(), sol.y.last().unwrap());
}
```

For workflows using `odeint`, the configured interface accepts per-component
tolerances, step budgets, critical times, Jacobians and bandwidths. Set `mxordn`
or `mxords` to limit the Adams or BDF order. `odeint_full_output` also returns
the internal step size and time, cumulative step/RHS/Jacobian counts, method
order and last method used for every output after the initial row:

```rust
use fsci_integrate::{odeint_full_output, OdeintOptions};

let output = odeint_full_output(
    &mut |y, _t| vec![-y[0]],
    &[1.0],
    &[0.0, 0.1, 1.0],
    &OdeintOptions {
        mxordn: 4,
        mxords: 2,
        ..Default::default()
    },
).expect("LSODA integration");
println!("solution: {:?}", output.y);
println!("RHS evaluations: {:?}", output.diagnostics.nfe);
println!("method history: {:?}", output.diagnostics.mused);
```

The diagnostic times (`tcur`) are the solver's internal times, which may pass
an output time before interpolation. Repeated output times retain the same
counters. Collecting this history does not evaluate the model again. A failed
integration returns a typed error, as the ordinary `odeint` interface does.

Carlson elliptic integrals (the entire `RC`/`RF`/`RD`/`RJ`/`RG` family is
exported as plain scalar functions):

```rust
use fsci_special::{elliprc, elliprf, elliprd, elliprj, elliprg};

fn main() {
    println!("RC(0.5, 1.0)            = {:.10}", elliprc(0.5, 1.0));
    println!("RF(0.5, 1.0, 2.0)       = {:.10}", elliprf(0.5, 1.0, 2.0));
    println!("RD(0.5, 1.0, 2.0)       = {:.10}", elliprd(0.5, 1.0, 2.0));
    println!("RG(0.5, 1.0, 2.0)       = {:.10}", elliprg(0.5, 1.0, 2.0));
    println!("RJ(1, 2, 3, 4)          = {:.10}", elliprj(1.0, 2.0, 3.0, 4.0));
}
```

> The `scipy.special`-shaped variants such as `ellipk(m)` live on the
> tensor-flavored runtime API (`ellipk(&SpecialTensor, RuntimeMode) ->
> SpecialResult`) so they participate in the audit and mode model. Reach for
> the Carlson scalars above when you want a plain `f64`-in / `f64`-out helper.

---

## Design Philosophy

FrankenSciPy commits to five principles.

### 1. Numerical stability outranks speed

The compatibility doctrine has two modes that must coexist:

- **Strict mode** maximizes observable SciPy parity. No behavior-altering repairs; the user gets exactly what SciPy would have done, including its known edge-case quirks.
- **Hardened mode** preserves the API contract but adds bounded defensive recovery for malformed inputs and ill-conditioned regimes. Recoveries are logged. Unknown incompatible features fail-closed.

In both modes, the tolerance contracts on scoped V1 routines are guarded by the conformance harness. **No optimization may weaken them.**

### 2. Memory safety, by construction

`#![forbid(unsafe_code)]` is declared at the workspace level. Where a narrow unsafe primitive is genuinely unavoidable (so far it has not been), the rule is that it must be isolated behind an audited interface with property tests. There is no FFI to LAPACK, no inline assembly, no `transmute`.

### 3. No tokio

Every numerical kernel is synchronous and returns a `Result`; the workspace owns no async runtime and `cargo tree -i tokio` is empty. The only async-capable dependency is [asupersync](https://github.com/Dicklesworthstone/asupersync), and today exactly one piece of it is consumed: its RaptorQ systematic encoder, used by `fsci-conformance` for artifact sidecars. The tokio ecosystem (`tokio`, `hyper`, `reqwest`, `axum`, `async-std`, `smol`, and anything that transitively depends on them) is forbidden.

This makes FrankenSciPy trivially embeddable in any host runtime without dragging in a global async ecosystem.

### 4. Differential conformance against the real SciPy

Differential tests live in `crates/fsci-conformance/tests/diff_*.rs` (733 files). Most carry an inline Python script that runs the same inputs through `scipy.*` in a live interpreter and compares under a tolerance named in the file; a minority compare against NumPy, a closed form, or a self-consistency property. Sixteen packet-level oracle scripts in `crates/fsci-conformance/python_oracle/` capture reference outputs for the fixture packets.

With `FSCI_REQUIRE_SCIPY_ORACLE=1` (set in CI) a test whose SciPy process cannot start fails instead of skipping; without it the live-SciPy tests skip. Individual cases whose SciPy call raises are still dropped inside a test, so a diff file can compare fewer cases than it lists; files are being moved to assert their compared-case count.

### 5. Durable, audited artifacts

The conformance harness, benchmark baselines, migration manifests, reproducibility ledgers, and long-lived state snapshots all carry **RaptorQ systematic-encoding sidecars**. Each artifact bundle ships with:

1. A repair-symbol generation manifest.
2. An integrity scrub report.
3. A decode proof artifact for each recovery event.

The artifact topology is locked, the contract schemas (`behavior_ledger.schema.json`, `contract_table.schema.json`, `threat_matrix.schema.json`) are governance-gated, and changes require an explicit proposal in the beads tracker.

---

## Architecture

The data flow of a CASP solve (`solve`, `solve_with_casp`, `solve_with_audit`, and friends):

```text
                ┌──────────────────────────────────────────────────────┐
                │   Public domain API (fsci-linalg, fsci-opt, …)       │
                └────────────────────────────┬─────────────────────────┘
                                             │  problem instance
                                             ▼
                ┌──────────────────────────────────────────────────────┐
                │   CASP algorithm selector (fsci-runtime)             │
                │     • probes structural + numerical evidence         │
                │     • posterior over condition states                │
                │     • argmin expected loss over solver actions       │
                └────────────────────────────┬─────────────────────────┘
                                             │  chosen action
                                             ▼
                ┌──────────────────────────────────────────────────────┐
                │   Numeric kernel (specialized per action)            │
                │     DirectLU │ PivotedQR │ SVDFallback │ FastPath    │
                └────────────────────────────┬─────────────────────────┘
                                             │  result + backward error
                                             ▼
                ┌──────────────────────────────────────────────────────┐
                │   Diagnostics + Audit Ledger                         │
                │     • emits AuditEvent (action, posterior, loss…)    │
                │     • feeds calibrator update                        │
                │     • surfaces failure → fallback evidence           │
                └──────────────────────────────────────────────────────┘
```

For iterative methods (`fsci-sparse`, `fsci-opt`) the default entry points use rule-based selectors; the opt-in portfolios described above record their decisions but do not yet feed residuals or convergence rates back into selection. For special-function evaluation (`fsci-special`) a rule-based region map picks between series, transformation and connection-formula branches.

---

## Conformance Harness

The conformance harness in `fsci-conformance` is a first-class subsystem with its own library, nine binaries, and an artifact tree under version control.

### Lanes

1. **Live-SciPy differential tests** (`tests/diff_*.rs`): each file builds its inputs, runs them through an inline SciPy script in a live interpreter, and compares. This is where most behavioural parity is checked; CI runs them in 15 shards against the pinned SciPy 1.17.1 / NumPy 2.4.3.
2. **Fixture packets** (`run_<family>_packet`, 17 families): pure Rust validation against fixture-embedded expected values. No SciPy required.
3. **Packet oracle capture** (`run_linalg_packet_with_oracle_capture` for linalg; `run_differential_test` for seven families): captures SciPy output for a packet and writes `parity_report.json` with its RaptorQ sidecar. The other families' packet runners compare against the fixture's stored expected values.

### Python oracles

Sixteen packet oracle scripts, one per subpackage plus the CASP runtime:

```text
crates/fsci-conformance/python_oracle/
├── scipy_arrayapi_oracle.py
├── scipy_cluster_oracle.py
├── scipy_constants_oracle.py
├── scipy_fft_oracle.py
├── scipy_integrate_oracle.py
├── scipy_interpolate_oracle.py
├── scipy_io_oracle.py
├── scipy_linalg_oracle.py
├── scipy_ndimage_oracle.py
├── scipy_optimize_oracle.py
├── scipy_runtime_casp_oracle.py
├── scipy_signal_oracle.py
├── scipy_sparse_oracle.py
├── scipy_spatial_oracle.py
├── scipy_special_oracle.py
└── scipy_stats_oracle.py
```

### Packets

Eighteen `FSCI-P2C-NNN` artifact packets exist today, plus the legacy `P2C-NNN` packet tree. Each packet directory is structured as:

```text
fixtures/artifacts/FSCI-P2C-XYZ/
├── anchor/            # SciPy oracle captures
├── contracts/         # behavior_ledger.json, contract_table.json, threat_matrix.json
├── differential/      # per-case diffs + decoder proofs
├── e2e/               # golden-journey end-to-end traces
├── evidence/          # solver-decision audit ledgers
├── perf/              # criterion baselines and tail-latency reports
└── threats/           # adversarial fixtures + recovery results
```

### Interactive dashboard

```bash
cargo run -p fsci-conformance --bin conformance_dashboard -- \
    --artifact-root crates/fsci-conformance/fixtures/artifacts \
    --packet-filter P2C-002
```

The dashboard is an `ftui` TUI: arrow keys to move, Tab to cycle panels, `r` to reload, `q` to quit. It loads packet state from disk, surfaces per-case diffs, and best-effort recovers from malformed artifacts so a single broken file doesn't take down the view.

### Companion binaries

The `fsci-conformance` crate ships eight companion binaries alongside the dashboard, each fulfilling one slice of the harness lifecycle:

| Binary | Purpose |
|---|---|
| `conformance_dashboard` | Interactive TUI for navigating packet results |
| `e2e_orchestrator` | Runs the registered end-to-end golden-journey scenarios and emits `e2e/*.json` |
| `fixture_regen` | Regenerates fixture bundles from a `--fixture <name>` and `--oracle <path>` pair; used to refresh tracked artifacts that derive from the oracle capture |
| `live_oracle_capture` | Captures fresh SciPy oracle outputs in required or fallback mode; the binary the CI G3b / G3c lanes drive |
| `benchmark_gate` | `--check-spec` validates the published `docs/baseline_*.json` against the spec §17 budgets; `--compare <dir>` diffs a fresh criterion export against them (used by hand, not in CI) |
| `raptorq_sidecar` | Generates and verifies the RaptorQ systematic-encoding sidecars for every packet bundle |
| `tolerance_lint` | Ratchet check over the `FSCI-P2C-*.json` fixtures (unexplained relaxations may only fall) and over every `tests/diff_*.rs` harness tolerance against the committed `fixtures/tolerance_baseline.json` — loosening or an unanchored contract fails the build; `--write-baseline` adopts tightenings and refuses loosened values |
| `adversarial_corpus` | Emits the adversarial fixture corpus (malformed metadata, NaN/Inf, degenerate shapes) with BLAKE3 manifests under an `--output-root` |
| `fuzz_triage` | Triages `fuzz/artifacts/` crashes: deduplicates by hash, promotes reproducers to regression fixtures, applies a retention horizon, and files `fuzz-finding` beads |

These map to CI gates G3b / G3c / G6 / G8 / G9 and can also be invoked locally during development.

---

## Algorithms and Internals

What follows is the technical-depth pass: which algorithms FrankenSciPy actually uses, how the mode model behaves at the boundary, what an audit-ledger entry contains on disk, the topology of conformance artifacts, the threat model, the asupersync integration story, and the discipline that gates every performance change.

### Numerical Recipes: What's Inside Each Kernel

| Routine | What FrankenSciPy uses |
|---|---|
| `solve` (dense) | Plain `solve` routes through a persistent thread-local `SolverPortfolio` per `RuntimeMode` and always returns a `SolveCertificate`: in Strict mode for n ≥ 128 (general / symmetric / positive-definite) it factors in `f32` and refines to `f64`, falling back to an in-house blocked LU or Cholesky while recording the $O(n)$ pivot-ratio `rcond_estimate` and action (`DirectLU` or `SymmetricFastPath`) into the persistent portfolio; below 128 it runs `solve_with_casp` directly on that persistent portfolio. `solve_with_casp` chooses among LU with partial pivoting (`DirectLU`: nalgebra's below n = 128, the blocked in-house LU from there), nalgebra QR (`PivotedQR`; no column pivoting despite the name) and nalgebra SVD (`SVDFallback`), with diagonal, triangular and symmetric fast paths. With the calibrated loss matrix, LU is chosen at every conditioning; QR, then the SVD, are the fallbacks when LU's backward error fails. |
| `lstsq` | SVD-based by default (in-house thin SVD); QR only for square full-rank systems. Strict-mode fast paths use normal equations via Cholesky plus one refinement step for tall systems (cols ≥ 128), a wide Cholesky path and a low-rank path. |
| `expm` | Adaptive Padé (degree 3/5/7/9/13) with scaling and squaring (Higham 2005, the algorithm SciPy uses); a truncated Taylor fallback is used only if the Padé solve fails. |
| `logm` | Symmetric input: eigendecomposition. Otherwise real Schur form with an element-wise Parlett recurrence (repeated eigenvalues via the first-derivative limit), and a complex Schur–Parlett when the Schur form has 2×2 blocks. No inverse scaling-and-squaring (SciPy's method); negative real eigenvalues give `NaN` rather than a complex logarithm — `complex::logm_real` is the SciPy-shaped entry point there (SciPy's `_logm`: complex Schur, then Al-Mohy–Higham inverse scaling and squaring). |
| complex `eig` / `schur` / `qr` / `lu` | `fsci_linalg::complex` transcribes the LAPACK routines SciPy calls: `zgetf2` pivoting (`izamax` on `|re| + |im|`), `zgeqr2`/`zung2r` (real `R` diagonal), `zgebal` + `zgehd2` + `zunghr` + the single-shift QR `zlahqr` + `ztrevc3` + `zgeev`'s eigenvector normalization. Against SciPy 1.17.1 on a 198-case corpus every factor agrees to ≤ 6.8e-15, with eigenvalues in SciPy's order; Schur vectors agree up to the diagonal unitary freedom `zlahqr` leaves to rounding. `eigh` and `svd` use nalgebra's complex reductions (vectors unique up to phase). |
| `sqrtm` | Symmetric input: eigendecomposition. Otherwise Schur decomposition plus an element-wise (not blocked) square-root recurrence on the triangular factor. |
| `funm` | Schur–Parlett on the complex Schur form: `func: Fn(Complex<f64>) -> Complex<f64>` is evaluated on the (possibly complex) eigenvalues, as SciPy does. Returns a real matrix and refuses a result with a non-negligible imaginary part. Like SciPy, exactly repeated eigenvalues are not resolved (use `expm`/`logm`/`sqrtm` there). |
| `eig` / `eigh` | `eig`: optional balancing, then nalgebra's real Schur (Francis double shift) with an in-house fallback. `eigh`: nalgebra `symmetric_eigen` below n = 512; from 512, in-house Householder tridiagonalisation, implicit-QR eigenvalues and inverse-iteration eigenvectors. |
| `eigs` (sparse) | Implicitly-restarted Krylov-Schur over `ncv = min(n, max(2k+1, 20))` with double-shift QR on the projected Hessenberg matrix for complex Ritz pairs, shift-invert OP (`sigma` with `splu`), generalized `M`, and `v0` starting vector; `converged` is checked against each pair's residual. |
| `eigsh` (symmetric sparse) | Thick-restart Lanczos (Wu & Simon) with full reorthogonalization over SciPy's `ncv = min(n, max(2k+1, 20))`, and ARPACK's relative convergence test; `converged` is the kernel's test AND an explicit residual check. It replaced a single-pass Krylov window and an earlier power-method prototype whose constant-seed bug on path Laplacians is described under **Case Studies**. |
| `gmres` | Restarted GMRES (default restart `min(n, 20)`) with Arnoldi via modified Gram-Schmidt, Givens rotations on the upper-Hessenberg factor, and SciPy's adaptive restart inner tolerance. `gmres_with_options` and its preconditioned counterpart expose restart length, absolute/relative tolerance, and restart-cycle budgets; convergence is checked against the true residual. |
| `qmr` | QMR (Freund–Nachtigal, as in the Templates book) without look-ahead, using the transpose of `A` for the dual sequence. |
| `lgmres` | Augmented Krylov subspace built from prior approximation-error vectors, which enter the Arnoldi basis as in SciPy; convergence is judged on the true residual with SciPy's `‖r‖ ≤ rtol·‖b‖`. |
| `minres` | Paige–Saunders MINRES: Lanczos tridiagonalisation with a Givens-QR update of the least-squares problem. |
| FFT | Mixed radix 2/3/4/5/7/11/13/17 for composite lengths, a direct DFT for primes ≤ 61, Rader's algorithm for larger primes and Bluestein for the rest. Plans are cached by (kind, shape, axes, normalization, real input) under a bounded cost-weighted LRU; twiddle, Bluestein and Rader tables are cached separately without a bound. |
| DCT/DST | Types I–IV in 1-D via the FFT; `dctn`/`idctn`/`dstn`/`idstn` support type II, applied one axis at a time. |
| RK23 / RK45 | Bogacki–Shampine 3(2) and Dormand–Prince 5(4) with SciPy's `select_initial_step`; `t_eval` samples and events use SciPy's cubic / quartic dense output. `nfev` counts as SciPy counts it. |
| DOP853 | Dormand–Prince 8(5,3), 12 stages, with SciPy's blended E5/E3 error norm; the derivative at the new point is evaluated explicitly (the method is not FSAL). The 7th-order dense output is SciPy's, including its three extra stages, which are evaluated and counted only on steps that are sampled. |
| BDF | SciPy's variable-order (1–5) NDF step for step: finite-difference or user-supplied analytic Jacobians, refreshed at most once per step, the LU kept across error rejections, and dense output from the difference array. `SolveIvpOptions.jac` and the stepwise `new_with_jacobian` constructor accept analytic callbacks; every evaluation validates matrix shape and finite entries. |
| Radau | SciPy's 3-stage Radau IIA step for step (`crates/fsci-integrate/src/radau.rs`): Newton in transformed variables with a real and a complex factor, the start extrapolated from the previous step, the predictive step-size controller, and dense output. Finite-difference and analytic Jacobians share the same refresh policy; analytic evaluations count toward `njev` without additional finite-difference RHS calls. |
| LSODA | ODEPACK's LSODA as SciPy runs it, ported from SciPy's `lsoda.c` (`crates/fsci-integrate/src/lsoda.rs`): variable-order Adams (1–12) and BDF (1–5) with automatic switching both ways, finite-difference or user Jacobian, `solve_ivp` stepping with `itask = 5` and SciPy's Nordsieck dense output, `odeint` with `itask = 1` at its defaults. On the live diff (`diff_integrate_lsoda.rs`) every step row and `odeint` row is bit-identical to SciPy 1.17.1, switch history and counts included. Banded Jacobians (`lband`/`uband`) are not implemented. |
| `solve_bvp` | SciPy's algorithm (Kierzenka–Shampine): 4th-order collocation with a C¹ cubic spline, damped Newton on the sparse collocation Jacobian (`fsci_sparse::splu`), residual-controlled mesh refinement, unknown parameters `p`, the singular term `S`, optional analytic Jacobians. On the SciPy test problems it takes SciPy's iterations and mesh exactly. |
| `quad` | QUADPACK ported routine by routine (`crates/fsci-integrate/src/quadpack.rs`): `qagse` (GK21 with Wynn-epsilon extrapolation), `qagie` for infinite ranges, `qagpe` for break points, and the weighted `qawoe` / `qawfe` / `qawse` / `qawce`; `limit` is the number of subintervals, as in SciPy. |
| Romberg | Trapezoidal rule with Richardson extrapolation of the order-2k errors. |
| `monte_carlo_integrate` | Plain Monte Carlo with an LCG generator and a variance-based error estimate; the seed is an explicit argument. |
| `qmc_quad`, `qmc_quad_with_options` | Quasi-Monte Carlo with independently scrambled Halton estimates (up to 32 dimensions), reproducible seeds, configurable workers, and a standard error across estimates. A single estimate has an undefined standard error. |
| Minimizers | Each method has its own kernel: Nelder-Mead with full simplex bookkeeping, BFGS with an Armijo backtracking line search, L-BFGS-B as projected L-BFGS, Powell with SciPy's Brent / bounded-Brent line searches, Newton-CG with truncated CG, TNC, trust-ncg / dogleg / trust-exact / trust-krylov as SciPy's trust-region driver with its CG-Steihaug, dogleg, Moré–Sorensen, and GLTR Lanczos (with hotstart across radius shrinkages) subproblems (matching SciPy's iterates and evaluation counts when given `hess` or `hessp`; trust-exact without `hess`, which SciPy refuses, runs fsci's own BFGS-model trust region), SLSQP as Kraft's algorithm (a port of SciPy's C translation, matching its iterates on the Hock–Schittkowski test problems) with constraints and bounds, and trust-constr as SciPy's Byrd–Omojokun trust-region SQP (equality constraints only, or none) and trust-region interior-point method (any inequality or bound), with its QR/SVD/augmented-system projections, projected CG, BFGS Hessians and Lagrange multipliers (dense Jacobians only). COBYLA is Powell's algorithm transcribed from the PRIMA translation SciPy runs (`scipy._lib.pyprima`), with constraints and bounds, evaluating NumPy's linear algebra in NumPy/OpenBLAS's order so that it reproduces SciPy's iterates bit for bit on the conformance problems. |
| Root finders | brentq, brenth (brentq under another name), ridder, toms748, bisect, newton, halley, secant, anderson, broyden1/2, fsolve, lm_root; no automatic fallback between bracketing and Newton-type methods. |
| Global optimizers | Differential Evolution, Basin Hopping, dual annealing as classical simulated annealing (no Tsallis visiting distribution), SHGO as a sampling grid plus multistart L-BFGS-B (no simplicial homology), Particle Swarm, brute force. |
| LP / MILP | `linprog` returns HiGHS's result shape (`con`, `slack`, and `ineqlin` / `eqlin` / `lower` / `upper` residuals and marginals) from fsci's own dense solvers: a bounded primal revised simplex (`highs` / `highs-ds`; HiGHS's is dual) with exact basis duals, and a Mehrotra predictor–corrector interior point method with crossover to a vertex (`highs-ipm`). No presolve, no scaling, no sparse input; on LPs with several optimal vertices or duals the answer can differ from HiGHS's while equally optimal. Depth-first branch-and-bound for MILP. |
| `linear_sum_assignment` | Jonker–Volgenant shortest augmenting path (SciPy's algorithm) in `fsci-opt`; rectangular inputs are handled by transposition. |
| Hypergeometric `2F1` | A rule-based region map: series, Pfaff and Euler transformations, terminating cases and the 1 − z connection formulas (DLMF 15.8.4 / 15.8.10). The opt-in CASP selector is not used by `hyp2f1`. |
| Bessel `J`/`Y` | `j0`/`j1`/`y0`/`y1` use Cephes rational approximations; `jv` uses series, Hankel asymptotics and Miller recurrence, with overflow and underflow guards. |
| Carlson elliptic | Duplication for `RF`, `RD` and `RJ`; `RG` from `RF` and `RD` (DLMF 19.21.10); `RC` in closed form. |
| Special function `gamma` family | Cephes-derived kernels for `Γ` and `ln Γ` (Lanczos only in the tails); `polygamma` and `pentagamma` via shift-then-asymptotic. |
| Distribution moments | Closed form where derivable, adaptive quadrature (Simpson, tanh-sinh or Gauss–Kronrod) otherwise. The trait defaults return `NaN` for any moment a distribution does not implement, not only for divergent ones. |

### Mode Model: Strict vs Hardened, in detail

Every routine that participates in CASP is parameterized by a `RuntimeMode`. The two modes differ at three precise boundaries:

| Aspect | `RuntimeMode::Strict` | `RuntimeMode::Hardened` |
|---|---|---|
| Malformed input (non-square matrix, mismatched dimensions) | Fail-closed with `LinalgError`; emit a `FailClosed` audit event with the input fingerprint and reason | Same as Strict; malformed input is *always* fail-closed |
| Non-finite entries (NaN, Inf) | Rejected when `SolveOptions::check_finite = true` (the default) | Rejected, including when `check_finite = false` in the routines that check it; no routine repairs non-finite input |
| Very large matrices | No dimension cap (resource budgeting is the caller's job) | Hard cap at `HARDENED_MAX_DIM = 10_000` in the crates listed below; oversize input is fail-closed |
| Ill-conditioned input near `rcond ≈ 0` | CASP solves with LU, falling back to QR and then the SVD if LU's backward error fails; result returned with `warning = Some(LinalgWarning::IllConditioned { reciprocal_condition })` and the audit certificate records the chosen action and posterior | Rejected with `ConditionTooHigh` below `rcond = 1e-14` rather than solved; no regularization is applied |
| Calibrator drift | When the drift counter's miscoverage exceeds its target, `SolverPortfolio::select_action` overrides the loss-minimizing pick and returns `SolverAction::SVDFallback` directly | Same |

In practice Hardened mode mostly **rejects** more than Strict does; it does not repair input. A typical migration pattern: use `Strict` in the conformance harness and during local development (so behavior matches SciPy), and `Hardened` where a caller would rather get a typed rejection than a result computed from dubious input.

#### Participating Crates

The mode split is implemented per crate, not uniformly. What exists today:

| Crate | Mode-aware entry points | `HARDENED_MAX_DIM` cap |
|---|---|---|
| `fsci-linalg` | `mode` on `SolveOptions` / `InvOptions` / `LstsqOptions` / `PinvOptions` / `DecompOptions` / `TriangularSolveOptions`; `solve_with_casp`; `*_with_audit` for `solve`, `solve_triangular`, `solve_banded`, `inv`, `det`, `lstsq`, `pinv` | yes |
| `fsci-opt` | `mode` on `MinimizeOptions` / `RootOptions` / `LeastSquaresOptions`; `minimize_with_audit` | DIRECT only |
| `fsci-sparse` | `mode` on `SolveOptions` / `IterativeSolveOptions` / `LuOptions` / `IluOptions` / `ExpmOptions`; `spsolve_with_audit`; format conversions `*_with_mode` | no |
| `fsci-integrate` | `mode` on `SolveIvpOptions`; `solve_ivp_with_audit` | no |
| `fsci-fft` | `mode` on `FftOptions`; `fft*_with_audit` | no |
| `fsci-special` | `gamma_with_audit` | no |
| `fsci-signal` | `czt_with_mode`, `czt_with_mode_and_audit` | yes |
| `fsci-ndimage` | `gaussian_filter_with_mode`, `spline_filter1d_with_mode` | yes |
| `fsci-interpolate` | `Interp1d::new_with_audit` | yes |
| `fsci-spatial` | `KDTree::new_with_mode` | yes |
| `fsci-cluster` | `kmeans_with_mode` | yes |
| `fsci-io` | `mmread_with_mode` | yes |
| `fsci-stats` | none | no |


### Audit Ledger: Schema and Lifecycle

There are **two complementary records** in flight:

1. **`SolveCertificate`** is synchronously returned on every `solve_with_casp`-style call. It carries the full CASP decision data needed for replay (action, rcond estimate, structural evidence, posterior over condition states, expected losses, chosen expected loss, fallback-active flag).
2. **`AuditEvent`** is appended to the configured `SyncSharedAuditLedger` for *forensic* events: mode decisions, bounded recoveries, fail-closed rejections, CASP decisions, and alien-artifact decisions. The shape, taken straight from `crates/fsci-runtime/src/evidence.rs`:

```rust,ignore
pub struct AuditEvent {
    pub timestamp_ms:       u64,    // Unix milliseconds
    pub input_fingerprint:  String, // "blake3:<hex>" of the routine and all its inputs (see below)
    pub action:             AuditAction,
    pub outcome:            String, // human-readable result summary
}

pub enum AuditAction {
    ModeDecision         { mode: RuntimeMode },
    BoundedRecovery      { recovery_action: String },
    FailClosed           { reason: String },   // a machine-matchable code
    AlienArtifactDecision{ decision: Box<AlienArtifactDecision> },
    CaspDecision {
        portfolio: String,                     // "solver", "sparse", ...
        mode: RuntimeMode,                     // the mode the call ran in
        action: String,                        // the action that produced the answer
        posterior: Vec<f64>,
        expected_losses: Vec<f64>,             // every action's, in the portfolio's order
        chosen_expected_loss: f64,
        fallback: bool,
        evidence: BTreeMap<String, EvidenceValue>, // e.g. rcond_estimate, structural_evidence
    },
}
```

Serialized via `serde_json` with `#[serde(tag = "kind", rename_all = "snake_case")]`, so on disk an event looks like:

```jsonc
{
  "timestamp_ms":      1747432481253,
  "input_fingerprint": "blake3:8f4e…",
  "action": {
    "kind":   "fail_closed",
    "reason": "non_square_matrix"
  },
  "outcome": "rejected: 10x11 is not square"
}
```

Every error an audited routine returns is recorded as exactly one `FailClosed` event, in either mode, after the call's other events, with a code (`non_finite_input`, `singular_matrix`, `spsolve_with_casp::rhs_mismatch`) as its reason. `crates/fsci-conformance/tests/audit_failclosed_property.rs` checks this for all 46 audited routines. `solve_with_audit` and `spsolve_with_audit` record their CASP choice as a `CaspDecision`.

The input fingerprint is `fsci_runtime::Fingerprinter`'s BLAKE3 over the routine's name and every input value, shape and option. Values are hashed bit for bit, so `-0.0` and NaN payloads count. The encoding is self-delimiting and documented on `Fingerprinter`, and each audited routine's records are listed at its audit site, so a caller can recompute a fingerprint. Function-valued inputs (objectives, right-hand sides, event functions) are hashed by presence only. Every event of one call carries the same fingerprint, and two requests share one only if the routine, inputs and options all match exactly.

Each of the five portfolios (solver, sparse, opt, ODE, hypergeometric) keeps its evidence in a buffer bounded by `evidence_capacity` that evicts FIFO once full, and exports it through the `PortfolioEvidence` trait: `evidence()` and `serialize_jsonl()`, one line per decision, carrying the portfolio's name and mode beside the entry. The `AuditLedger` is unbounded by default. `AuditLedger::with_capacity(n)` (or `shared_with_capacity(n)`) keeps the newest `n` events, evicting the oldest first and counting the evictions (`evicted()`, serialized as `evicted`). `AuditLedger::shared()` returns a new `Arc<Mutex<AuditLedger>>` (a `SyncSharedAuditLedger`) on every call, so to share one ledger across threads, clone that handle.

CASP decisions are replayable through the *certificate*. The portfolio's posterior depends on the outcomes it has recorded, so a certificate carries `decision.state_digest`: `SolverPortfolio::state_digest()`, a BLAKE3 over its mode, loss matrix, outcome counts and calibrator state when it decided. It also records the portfolio's own choice, `decision.action`, before SciPy's structure order, `lstsq`/`pinv`'s SVD or a fallback made it the certificate's `action`. `fsci_linalg::replay_decision(&certificate, &snapshot)` feeds the certificate's `(rcond_estimate, structural_evidence)` back into the snapshot's `select_action()` and compares the choice, the posterior, every expected loss and the chosen one's, bit for bit. A snapshot in any other state is refused by its digest. `crates/fsci-conformance/tests/e2e_casp_replay.rs` replays 1,000 solves made through one persistent portfolio, each against a snapshot taken before its solve. It checks that the portfolio as it stands after a solve, a snapshot with one outcome count changed, and a certificate with one posterior bit flipped are all rejected.

### Conformance Artifact Topology

There are two coexisting packet shapes today:

**Current `FSCI-P2C-NNN` packets** ship a *flat* layout, with the oracle capture and parity sidecars at the packet root and per-case diffs in subdirectories:

```text
fixtures/artifacts/FSCI-P2C-002/
├── oracle_capture.json             # raw SciPy oracle output for this packet
├── parity_report.json              # FrankenSciPy-vs-oracle parity tallies
├── parity_report.raptorq.json      # RaptorQ systematic-encoding sidecar
├── parity_report.decode_proof.json # RaptorQ decode-proof artifact
├── diff/                           # per-case JSON diffs
├── differential/                   # dispatch-lane differential cases
└── e2e/                            # golden-journey end-to-end traces
```

**Legacy `P2C-NNN` packets** ship the older seven-subdirectory shape, kept for backwards reference:

```text
fixtures/artifacts/P2C-002/
├── anchor/      # raw SciPy oracle captures
├── contracts/   # locked-schema invariants for this packet
├── evidence/    # CASP audit-ledger snapshots aligned to the diff cases
├── perf/        # criterion baselines + tail-latency reports
└── threats/     # adversarial fixtures + recovery results
```

The three contract schemas kept in [`docs/schemas/`](docs/schemas/) (`behavior_ledger.schema.json`, `contract_table.schema.json`, `threat_matrix.schema.json`) are **topology-locked**: changes require an explicit governance proposal in the beads tracker, owner approval, a `docs/ARTIFACT_TOPOLOGY.md` update, and a zero-regression confirmation on all existing artifacts. CI gate G7 validates that every packet's contracts conform to the locked schemas. Converging the two packet layouts (legacy `P2C-*` and new `FSCI-P2C-*`) onto a single topology is one of the V1.0 roadmap items below.

### Security & Threat Model

The "defend against numerical instability abuse" doctrine is concrete. The threat matrix for every major subsystem covers at least the following classes:

| Threat class | Example | Defense |
|---|---|---|
| Malformed array metadata | A `Matrix` claiming `(rows=10, cols=10)` whose first row has 11 entries | Shape validation at the API boundary; fail-closed in both modes |
| Non-finite entries | `NaN` or `Inf` injected into solver input | Rejected at the API boundary (`check_finite`); Hardened also rejects where the check was disabled |
| Ill-conditioned-input DoS | Adversary submits a million `rcond≈1e-16` matrices to force the expensive SVD path | Hardened rejects `rcond < 1e-14` outright; there is no rate limit (the drift counter only forces `SVDFallback`, and plain `solve` builds a fresh portfolio per call) |
| Algorithmic complexity attacks | Pathological inputs that make adaptive integrators subdivide forever | Adaptive Gauss-Kronrod short-circuits on non-finite integrands; LGMRES guards lucky-breakdown; subdivision limits are enforced |
| Pathological convergence | Optimizers run forever | Every minimizer carries explicit `max_iter` + `max_fev` + `tol` budgets; budget exhaustion is a recoverable error, not a hang |
| Resource exhaustion | A user passes a `10⁹ × 10⁹` matrix | Hardened mode caps dimension at `HARDENED_MAX_DIM`; Strict mode trusts the caller |
| Artifact tampering | Someone edits `parity_report.json` post-hoc | RaptorQ systematic encoding produces a decode proof; integrity scrub runs in CI gate G8 |

For every major subsystem, the threat-matrix JSON enumerates the attacker capabilities, the defended invariants, and adversarial fixtures that exercise each invariant. Of the fuzz targets under `fuzz/`, the nine `p2c006_special_*` targets run nightly; the rest are run by hand.

### asupersync Integration

FrankenSciPy does not own an async runtime, and none of its public API is async. What [asupersync](https://github.com/Dicklesworthstone/asupersync) provides:

- **RaptorQ systematic encoding & decode replay proofs.** `fsci-conformance` uses `asupersync::raptorq::systematic::SystematicEncoder` to emit `*.raptorq.json` sidecars and `*.decode_proof.json` artifacts for parity reports, oracle captures and benchmark baselines. Decode-proof verification runs in CI gate G8 (`verify_raptorq_decode_recovery_proof`).
- **Sync primitives.** Standard library synchronization (`std::sync::{Mutex, RwLock, Arc}`) guards the FFT plan cache, the conformance report-writer lock, and calibrator state. No function takes a `Cx` and no test requires `LabRuntime`.

**Forbidden.** The workspace forbids `tokio`, `hyper`, `reqwest`, `axum`, `tower` (tokio adapter), `async-std`, `smol`, and any crate that transitively depends on them. `cargo tree -i tokio` returns empty on this workspace.

### Distribution Moment Surface

Every concrete distribution in `fsci-stats` implements `mean` and `var`. The other moments come from each type's own override where there is one; the trait defaults return `NaN` for a moment a distribution does not implement. Counted over `lib.rs` (107 continuous and 17 discrete trait impls): `mode` is overridden by 50 continuous and 16 discrete types, and `fit`/`try_fit` by 82 continuous types (where it is absent, `fit` panics and `try_fit` returns `FitError::NotImplemented`; some of the 82 are method-of-moments estimates rather than MLE). How each moment is computed where it is implemented:

| Method | Closed form (preferred) | Numerical fallback | Documented `NaN` |
|---|---|---|---|
| `skewness` | ~50 continuous + ~10 discrete (most named families) | Simpson on PDF, polygamma cumulants, raw-moment integration, U-substitution | Alpha, heavy-tail Pareto with `α ≤ 3`, etc., when the third moment diverges |
| `kurtosis` | ~50 continuous + ~10 discrete | Same as skewness | Same families when the fourth moment diverges |
| `entropy` | ~60 continuous + ~10 discrete | Simpson on PDF, quantile-space Simpson, arctan-compactified Simpson for fat-tailed continuous, change-of-variable Simpson for bounded-support cases | None; entropy is always well-defined for the supported families |
| `mode` | Closed form in most of the 50 continuous + 16 discrete overrides | Search over the pmf for some discrete families | Not implemented for the remaining continuous types |
| `fit` | Closed-form MLE where derivable (Normal, Exponential, Uniform, …); method-of-moments for several shape families; boundary fit for support-determined parameters | Numerical MLE via L-BFGS-B with explicit parameter bounds | `FitError::NotImplemented` from `try_fit` for the 25 continuous types without a fit |

Many of these closed forms have a live-SciPy differential test; coverage is per family rather than uniform.

### Multivariate normal probabilities

`MultivariateNormal` supports joint CDFs and direct rectangle probabilities,
including singular distributions constructed from an explicit `Covariance`:

```rust
use fsci_stats::{MultivariateNormal, MultivariateNormalCdfOptions};

let normal = MultivariateNormal::new(
    &[0.0, 0.0],
    &[vec![1.0, 0.6], vec![0.6, 1.0]],
)?;
let probability = normal.cdf(&[0.5, 1.0])?;
let estimate = normal.cdf_between_with_options(
    &[-1.0, -2.0],
    &[0.5, 1.0],
    MultivariateNormalCdfOptions {
        max_points: 262_144,
        abs_tol: 1e-10,
        seed: 42,
        ..Default::default()
    },
)?;
// estimate.value, estimate.error, estimate.evaluations, estimate.converged
# Ok::<(), fsci_stats::StatsError>(())
```

The normal and Student-t APIs share one integration engine and the same options
and result layout. Independent Gaussian coordinates reduce to products of
univariate probabilities. Correlated cases use conditional quadrature or seeded
integration, with a hard evaluation budget and an estimated error. The simple
`cdf` and `cdf_between` methods return the best estimate; use `_with_options`
to inspect convergence. An error estimate is not a guaranteed bound.

Rectangles use strict lower and inclusive upper bounds, including deterministic
coordinates. Rank-zero distributions are point masses, and rank-one distributions
reduce to a univariate interval. Normal marginals preserve the source covariance
representation: PSD modes already discarded stay deterministic, while explicitly
retained tiny diagonal variances remain random. Infinite probability bounds are
accepted; nonfinite distribution parameters, NaN bounds, dimension mismatches,
reversed bounds, and invalid integration controls return errors.

### Multivariate Student-t probabilities

`MultivariateT` supports joint CDFs and rectangle probabilities for positive
degrees of freedom. `new` takes positive-definite shape matrices;
`from_covariance` also accepts singular positive-semidefinite representations.
Setting `df` to `f64::INFINITY` selects the multivariate normal limit:

```rust
use fsci_stats::{MultivariateT, MultivariateTCdfOptions};

let distribution = MultivariateT::new(
    &[0.0, 0.0],
    &[vec![1.0, 0.6], vec![0.6, 1.0]],
    5.0,
)?;
let probability = distribution.cdf(&[0.5, -1.25])?; // approximately 0.1237858993
let rectangle = distribution.cdf_between(&[-1.0, -2.0], &[0.5, 1.0])?;
let estimate = distribution.cdf_with_options(
    &[0.5, -1.25],
    MultivariateTCdfOptions {
        max_points: 262_144,
        abs_tol: 1e-10,
        seed: 42,
        ..Default::default()
    },
)?;
// estimate.value, estimate.error, estimate.evaluations, estimate.converged
# Ok::<(), fsci_stats::StatsError>(())
```

For finite degrees of freedom, the matrix is the distribution's **shape**, not
its covariance; diagonal shape still gives dependent Student-t coordinates
through their common random scale. At infinite degrees of freedom, `shape` is
the normal covariance and diagonal matrices give independent coordinates,
whose rectangle probabilities are computed as products of univariate masses.
Unbounded coordinates integrate out exactly. The remaining integral uses the
conditional Student-t distribution, with adaptive quadrature for two random
directions and eight independently shifted Sobol nets for three through 33.
Above that range it uses seeded Monte Carlo integration. Infinite bounds are
accepted; NaNs, dimension mismatches, and reversed rectangle bounds are errors.

`cdf` and `cdf_between` return the best estimate with the default budget of 131,072
integrand evaluations. Their `_with_options` variants also report an error
estimate and whether it meets the requested tolerance. For randomized integration,
the reported error starts with three standard errors across the eight batches and
includes conservative allowances for unresolved transitions or unsampled rare
events. It is not a guaranteed bound. Narrow conditional scales, including nearly
singular correlations, prevent a convergence claim until sufficiently resolved.
Inspect `converged` and increase `max_points` when needed. A fixed
seed reproduces this implementation's integration points; it does not reproduce
NumPy's random stream. The Gaussian limit also applies to densities, batch
densities, covariance, entropy, marginals, and random sampling.

Singular shapes retain exact coordinate relationships and deterministic
coordinates. The integrator keeps every coordinate constraint while conditioning
only on the retained random directions. Point masses and rank-one probabilities
use exact reductions with zero integration evaluations:

```rust
use fsci_stats::{Covariance, MultivariateT};

let shape = Covariance::from_psd(&[vec![1.0, 1.0], vec![1.0, 1.0]])
    .expect("positive-semidefinite shape");
let distribution = MultivariateT::from_covariance(&[0.0, 0.0], &shape, 1.0)?;
assert_eq!(distribution.rank(), 1); // Both coordinates are the same Cauchy variable.
let rectangle = distribution.cdf_between(&[-1.0, -1.0], &[1.0, 1.0])?;
assert!((rectangle - 0.5).abs() < 1e-12);
# Ok::<(), fsci_stats::StatsError>(())
```

Rectangle bounds always mean `lower < X <= upper`, including deterministic
coordinates. Singular densities and entropy use volume on the affine support,
with the retained rank and pseudo-determinant; this differs from SciPy's
ambient-dimension pseudo-density for singular finite-df shapes. A rank-zero
distribution has unit density at its location, zero entropy, and zero covariance.
Marginals project retained modes, so discarded variance cannot reappear.
General spectral projections apply `Covariance::from_psd`'s numerical rank
policy; diagonal projections and full coordinate permutations preserve supplied
positive modes.

Density calculations use gamma recurrence and scaled radial arithmetic to retain
accuracy for large finite degrees of freedom and extreme tail observations,
including cases where the squared Mahalanobis distance is not representable.

### Comparison with the prior Rust numerical ecosystem

| Project | Scope | What FrankenSciPy adds |
|---|---|---|
| [`nalgebra`](https://github.com/dimforge/nalgebra) | Linear algebra primitives | A SciPy-shaped surface (1,194 same-named public equivalents by the name census, vs. low-level matrix ops), CASP runtime selection, audit ledger, mode model |
| [`ndarray`](https://github.com/rust-ndarray/ndarray) + `ndarray-linalg` | N-dimensional arrays with optional LAPACK FFI | No FFI to LAPACK (`#![forbid(unsafe_code)]`), full SciPy-shape numerical surface, conformance against SciPy |
| [`rustfft`](https://github.com/ejmahler/RustFFT) | FFT only | DCT/DST, FHT, Hilbert analytic signal; conformance against `scipy.fft` |
| [`argmin`](https://github.com/argmin-rs/argmin) | Optimization framework | Full `scipy.optimize` parity surface (minimizers + roots + curve_fit + global + LP/MILP), CASP minimizer selector |
| [`linfa`](https://github.com/rust-ml/linfa) | ML algorithms | Numerical kernels under those algorithms, distribution moment surface, hypothesis tests, QMC engines |
| [`statrs`](https://github.com/statrs-dev/statrs) | Statistical distributions | 95+ continuous and 10+ discrete distributions vs. ~20, full closed-form moment surface, full SciPy-parity tests, QMC engines |
| [`peroxide`](https://github.com/Axect/Peroxide) | Numerical methods | Audit ledger, mode model, conformance harness, much larger surface area |

FrankenSciPy is *not* a "use this instead" replacement for these crates if you only need one corner of the numerical surface; they are excellent at what they do. Reach for FrankenSciPy when you want the full SciPy-shape API and a runtime that emits decision certificates.

### Performance Discipline

The mandatory optimization loop for any change that claims to be a performance win:

1. **Baseline.** Record `p50` / `p95` / `p99` and memory budget for the affected criterion bench. The baseline goes into `fixtures/artifacts/FSCI-P2C-XYZ/perf/baseline.json`.
2. **Profile.** Identify the real hotspots using `cargo flamegraph` or `perf record`. **No optimization is allowed on guessed hotspots.**
3. **Implement one lever.** A single, focused change with a documented expected effect.
4. **Prove behavior unchanged.** Re-run the relevant differential conformance lane; the parity report must show no new diffs.
5. **Re-baseline and emit delta artifact.** The criterion delta goes into `perf/delta.json` next to the baseline; CI gate G6 compares.

Optimizations that pass all five steps land as commits with `perf(<crate>):` prefixes. Optimizations that fail any step are reverted or held in a beads issue until they pass.

### Python Oracle Workflow

Capturing fresh SciPy reference outputs is a first-class workflow:

```bash
# 1. Activate a venv with scipy installed
source .venv/bin/activate

# 2. Capture a packet's oracle into the locked artifact tree
cargo run -p fsci-conformance --bin live_oracle_capture -- \
    --packet FSCI-P2C-002 \
    --output crates/fsci-conformance/fixtures/artifacts/FSCI-P2C-002/anchor/oracle_capture.json

# 3. Generate the RaptorQ sidecar for durability
cargo run -p fsci-conformance --bin raptorq_sidecar -- \
    --generate crates/fsci-conformance/fixtures/artifacts/FSCI-P2C-002/anchor/oracle_capture.json

# 4. Re-run the differential lane against the freshened oracle
cargo test -p fsci-conformance --test diff_linalg -- --nocapture

# 5. If the parity report is clean, commit both the oracle and the sidecar
git add crates/fsci-conformance/fixtures/artifacts/FSCI-P2C-002/anchor/
git commit -m "anchor(FSCI-P2C-002): refresh SciPy oracle to <scipy-version>"
```

The full workflow (capture, regen, provenance, CI lane) lives in `docs/ORACLE_WORKFLOW.md`.

### Roadmap to V1.0

V1.0 is gated on the following items. Items 2, 4 and 6 are complete; 1, 3, 5 and 7 are open:

1. **Surface and behavioural coverage** — `scripts/symbol_census.py` across 33 SciPy 1.17.1 modules (`1,555` public symbols; `16` N/A; `1,539` applicable) reports **`1,495` declared (`97.1%`)**, **`1,525` real (`99.1%`)**, and **`891` differentially compared (`57.9%`)** (see [`PARITY-COVERAGE.md`](docs/planning/PARITY-COVERAGE.md) and [`symbol_census.json`](docs/planning/symbol_census.json)). The remaining **14 missing symbols** (ARFF/MATLAB/WAV error/warning classes, `ArpackError`, `MatrixRankWarning`, `make_distribution`, and 4 UNU.RAN sampling classes) and the `634` real-not-compared symbols are itemized in `docs/planning/census_dispositions.toml` and `docs/planning/symbol_census.json`.
2. **The three signal defects** originally listed here (`r1vok` periodogram/welch normalization, `cw6k2` iirnotch `r` approximation, `ot7tm` gausspulse envelope) closed on 2026-05-20.
3. **CI that stays green.** The workflow was restructured on 2026-09-03 (`frankenscipy-liel6`); the first fully green fan-out was run [`34180840286`](https://github.com/Dicklesworthstone/frankenscipy/actions/runs/34180840286) on 2026-09-08 (43/43 jobs). Subsequent full fan-outs passed on 2026-09-25 ([`36123052714`](https://github.com/Dicklesworthstone/frankenscipy/actions/runs/36123052714), 45/45 jobs) and 2026-09-28 (`37116491361`, G3 green); sustaining streak stability is tracked under `frankenscipy-zbtht`.
4. **Array API role decided (descoped from V1.0 blocker).** `fsci-arrayapi` serves as the reference backend-negotiation and broadcasting specification for conformance validation (`frankenscipy-0cxgm`); canonical container migration across domain crates is deferred post-V1.0 to preserve bit-identity and stability contracts.
5. **Extend CASP beyond `fsci-linalg`.** Opt-in portfolio types exist for sparse, optimize, ODE and hypergeometric selection (`SparseSolverPortfolio`, `OptSolverPortfolio`, `OdeSolverPortfolio`, `HyperSolverPortfolio`). Audited entry points exist for dense solve (`solve_with_casp` / `solve_with_audit`), sparse (`spsolve_with_casp` / `spsolve_with_audit`), optimize (`minimize_with_casp_portfolio_and_audit`), ODE (`solve_ivp_with_casp_portfolio_and_audit`) and hypergeometric selection (`select_hypergeometric_branch_with_casp_and_audit`). The non-linalg portfolios' features are mostly caller-supplied, their loss matrices are hand-set, and no default entry point uses them; making them evidence-driven, empirically calibrated and auto-extracted is tracked under `frankenscipy-xzuno` and the `frankenscipy-7tb8d` epic (including `frankenscipy-7tb8d.3`). The strict/hardened split with `HARDENED_MAX_DIM` is real in `fsci-linalg` and in one entry point each of signal, ndimage, interpolate, spatial, cluster and io (see **Participating Crates**).
6. **Tagged 0.x release with publish-to-crates.io workflow.** Completed with Git tag `v0.2.0`; all workspace crates (`fsci-linalg`, `fsci-sparse`, `fsci-opt`, `fsci-integrate`, `fsci-fft`, `fsci-special`, `fsci-runtime`, `fsci-stats`, etc.) are now published on crates.io at version `0.5.1` with full `#![forbid(unsafe_code)]` compliance.
7. **Converge the artifact topology.** Both the legacy `P2C-*` tree and the flat `FSCI-P2C-*` tree are present in `crates/fsci-conformance/fixtures/artifacts/`; migration is tracked under `frankenscipy-icmu7`.

`optimize.direct`, `stats.CensoredData` and `stats.Covariance` are implemented. The open work toward V1.0 is tracked in beads labelled `reality-check-2026-09-23` (capstone `frankenscipy-tit1y`); run `bv --robot-triage` for the live picture.

---

## CASP Internals, Code Patterns, and Glossary

These sections are reference material. Read them when you want to understand the CASP decision surface mathematically, walk through more usage patterns, find a specific algorithm, or learn how the project is developed day to day.

### CASP: The Decision Surface, Mathematically

The five moving parts of CASP are all reachable from `crates/fsci-runtime/src/lib.rs`:

#### 1. Condition posterior `P(state | rcond)` and per-decade Beta outcome updates

A soft assignment from a single scalar (the reciprocal condition estimate) to the four-state condition distribution, by *piecewise-linear blending* between four canonical centers in `log₁₀(rcond)` space:

```text
center( WellConditioned   ) = -2.0
center( ModerateCondition ) = -6.0
center( IllConditioned    ) = -11.0
center( NearSingular      ) = -16.0
```

`condition_posterior(rcond)` returns `[1, 0, 0, 0]` for `log₁₀(rcond) ≥ -2`, `[0, 0, 0, 1]` for `log₁₀(rcond) ≤ -16`, and a linearly-blended two-bucket mass in between, shifted toward worse-conditioned states as outcomes accumulate in that `log₁₀(rcond)` decade. NaN or non-positive `rcond` is treated as `NearSingular` by construction.

The choice of centers is deliberate: the boundaries align with the regimes where SciPy's own routine families (LAPACK's `gesv`, `gels`, `gelsd`) typically transition between numerical strategies.

#### 2. Expected loss per action

For each candidate action `a`, the expected loss combines the calibrated 6×4 loss matrix with the posterior and any recorded Beta failure-rate posterior in the current `log₁₀(rcond)` decade:

```text
E[loss(a)] = Σ_s  loss_matrix[a][s] · posterior[s]   (replaced on failure term by Beta posterior once attempts are recorded)
```

The action chosen is `argmin_a E[loss(a)]`, but the candidate set itself depends on the structural evidence. Only when the input is `Diagonal` does `DiagonalFastPath` enter the candidate set; only when it is `Triangular` does `TriangularFastPath`; only when it is `Symmetric` does `SymmetricFastPath`. General matrices choose among `{DirectLU, PivotedQR, SVDFallback}`.

#### 3. Conformal calibrator & anytime-valid E-process monitor

A `ConformalCalibrator { alpha: 0.05, window: 200 }` tracks the empirical miscoverage rate on the last 200 calls. Alongside it, `PolicyController` maintains a Waudby-Smith & Ramdas betting martingale (`EProcessMonitor`) over bounded nonconformity scores $X_t \in [0, 1]$ with Ville's inequality guarantee $\mathbb{P}_{H_0}(\exists t \ge 1 : E_t \ge 1/\alpha) \le \alpha$. If either detector triggers, `select_action()` overrides the loss-minimizing choice with `SolverAction::SVDFallback` and `solve_audited` records `BoundedRecovery("casp_eprocess_drift_alarm")`.

#### 4. Policy controller

`PolicyController` (in `policy.rs`) is held persistently inside `SolverPortfolio`, consumes `DecisionSignals` (`condition_number_log10`, `metadata_incompatibility_score`, `dispersion_Or_anomaly_score`), updates its `EProcessMonitor`, and emits `PolicyDecision` (`Allow` / `FullValidate` / `FailClosed`) under the caller's `RuntimeMode`.

#### 5. Evidence ledger

`SolverEvidenceEntry` records carry the rcond, the structural evidence, the chosen action, the component error bounds (`ComponentErrorBound`), and a follow-up `outcome` (success / numerical-warning / failure). The ledger is bounded by `evidence_capacity` and feeds both the Beta posterior and the calibrator window.

### More Code: Real-World Patterns

> The snippets below name real public functions and types; constructors and option-struct field sets are stable but may evolve before V1. When in doubt, run `cargo doc -p <crate>` for the live signatures.

#### Sparse Krylov solve (Conjugate Gradient)

```rust
use fsci_sparse::{CsrMatrix, Shape2D, cg, IterativeSolveOptions};

fn main() {
    // 5×5 SPD tridiagonal Laplacian, assembled directly in CSR
    // (data / column indices / row pointers, as scipy.sparse.csr_matrix takes them).
    let data = vec![
         2.0, -1.0,
        -1.0,  2.0, -1.0,
        -1.0,  2.0, -1.0,
        -1.0,  2.0, -1.0,
        -1.0,  2.0,
    ];
    let indices = vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4];
    let indptr = vec![0, 2, 5, 8, 11, 13];
    // The final flag asks the constructor to canonicalize (sort + merge duplicates).
    let a = CsrMatrix::from_components(Shape2D::new(5, 5), data, indices, indptr, true)
        .expect("CSR build");
    let b = vec![1.0, 0.0, 0.0, 0.0, 1.0];

    let mut opts = IterativeSolveOptions::default();
    opts.max_iter = Some(100);
    opts.tol = 1e-10;

    let result = cg(&a, &b, None, opts).expect("cg");
    println!("solution = {:?}", result.solution);
    println!("converged = {}, iterations = {}, residual = {:.3e}",
        result.converged, result.iterations, result.residual_norm);
}
```

#### Signal: zero-phase Butterworth band-pass

```rust
use fsci_signal::{butter, filtfilt, FilterType};

fn main() {
    let fs   = 1_000.0;            // 1 kHz sample rate
    let nyq  = fs / 2.0;
    let band = [50.0 / nyq, 200.0 / nyq];

    // 4th-order Butterworth band-pass; returns BaCoeffs { b, a }
    let coeffs = butter(4, &band, FilterType::Bandpass).expect("design");

    // Synthesize a 100 Hz tone
    let n: usize = 2048;
    let mut x = vec![0.0_f64; n];
    for (i, xi) in x.iter_mut().enumerate() {
        let t = i as f64 / fs;
        *xi = (2.0 * std::f64::consts::PI * 100.0 * t).sin();
    }

    // Zero-phase forward/reverse application
    let y = filtfilt(&coeffs.b, &coeffs.a, &x).expect("filtfilt");
    println!("first 5 filtered samples: {:?}", &y[..5]);
}
```

#### Control systems: multiple inputs, outputs, and state trajectories

`StateSpaceMimo` accepts matrix-valued `A`, `B`, `C`, and `D`, including
zero-state static gains. `lsim` supports linear or zero-order-hold inputs;
`dlsim` accepts a sampling period and optional input timestamps. Both return
`StateSpaceResponse { t, y, x }`, retaining every output and state column.
Pass `RuntimeMode::Hardened` to enforce dimension and sample-count bounds.

`to_discrete` supports zero-order hold, first-order hold, impulse matching,
Euler, backward differencing, and generalized bilinear transforms (including
Tustin). The transfer-function `cont2discrete` entry point uses the same kernel
and supports the same methods. FOH and generalized bilinear transforms use
SciPy's transformed state coordinates; their initial-state mapping is documented
on `StateSpaceMimo::to_discrete`. ZOH retains the continuous state coordinates.

```rust
use fsci_signal::{RuntimeMode, StateSpaceMimo};

fn main() -> Result<(), fsci_signal::SignalError> {
    let system = StateSpaceMimo::new(
        vec![vec![-1.0, 0.0], vec![0.0, -2.0]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        vec![vec![1.0, 1.0]],
        vec![vec![0.0, 0.0]],
    )?;
    let times: Vec<f64> = (0..101).map(|i| f64::from(i) * 0.02).collect();
    let inputs = vec![vec![1.0, -0.5]; times.len()];
    let response = system.lsim(Some(&inputs), &times, None, false, RuntimeMode::Strict)?;
    println!("final state: {:?}", response.x.last());
    println!("final output: {:?}", response.y.last());
    let discrete = system.to_discrete(0.02, "zoh", None, RuntimeMode::Strict)?;
    let sampled = discrete.dlsim(&inputs, None, None, RuntimeMode::Strict)?;
    println!("sampled final state: {:?}", sampled.x.last());
    Ok(())
}
```

#### FFT round-trip

```rust
use fsci_fft::{rfft, irfft, FftOptions};

fn main() {
    let signal: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.01).sin()).collect();
    let opts = FftOptions::default();

    let spectrum = rfft(&signal, &opts).expect("rfft");
    let reconstructed = irfft(&spectrum, Some(signal.len()), &opts).expect("irfft");

    // The plan cache is shared and warmed after the first call at this length;
    // identical (length, direction, normalization) requests are dispatched to
    // the cached plan rather than rebuilt.
    println!("max round-trip error = {:.3e}",
        signal.iter().zip(&reconstructed)
              .map(|(a, b)| (a - b).abs())
              .fold(0.0_f64, f64::max));
}
```

#### KDTree nearest-neighbor

```rust
use fsci_spatial::KDTree;

fn main() {
    let points = vec![
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 1.0],
        vec![0.5, 0.5],
    ];
    let tree = KDTree::new(&points).expect("build");
    let (idx, dist) = tree.query(&[0.6, 0.4]).expect("query");
    println!("nearest neighbor: point {:?} at distance {:.4}", points[idx], dist);
}
```

#### Hypothesis test + bootstrap confidence interval

```rust
use fsci_stats::{ttest_ind_welch, bootstrap_ci};

fn main() {
    let a = vec![5.1, 5.3, 5.0, 4.9, 5.2, 5.4, 5.1];
    let b = vec![4.8, 4.7, 4.9, 5.0, 4.8, 4.6, 4.9];

    // Welch's two-sample t-test (unequal variances)
    let t = ttest_ind_welch(&a, &b);
    println!("Welch t  = {:.4}, p = {:.4}", t.statistic, t.pvalue);

    // Percentile bootstrap 95% CI on the mean of `a`
    let stat = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let (ci_low, ci_high) = bootstrap_ci(&a, stat, 9_999, 0.95, 42);
    println!("mean(a) 95% CI = [{:.4}, {:.4}]", ci_low, ci_high);
}
```

#### Weighted kernel density estimates

`GaussianKde::try_new` and `GaussianKdeNd::try_new` accept optional sample
weights and `KdeBandwidth::{Scott, Silverman, Factor}`. Automatic bandwidths
use the effective sample size, and covariance uses the unbiased weighted
estimate. `Factor` multiplies the sample standard deviation or Cholesky
factor; `GaussianKde::with_bandwidth` takes an absolute bandwidth.

Both types provide direct `logpdf`/`logpdf_many`, `effective_sample_size`,
and Gaussian/KDE product integrals. The one-dimensional type also provides
`integrate_box_1d`, including infinite bounds and small tail probabilities.
Multidimensional observations and query points use one row per observation.

```rust
use fsci_stats::{GaussianKde, KdeBandwidth};

fn main() -> Result<(), fsci_stats::StatsError> {
    let data = [-2.0, -0.5, 0.3, 1.2, 2.1];
    let weights = [1.0, 2.0, 0.5, 3.0, 1.0];
    let kde = GaussianKde::try_new(&data, Some(&weights), KdeBandwidth::Silverman)?;
    println!("effective sample size: {}", kde.effective_sample_size());
    println!("probability in [-1, 1]: {}", kde.integrate_box_1d(-1.0, 1.0));
    println!("tail log density: {}", kde.logpdf(100.0));
    println!("overlap with N(0, 1): {}", kde.integrate_gaussian(0.0, 1.0)?);
    Ok(())
}
```

#### QMC sampling for a low-discrepancy design

```rust
use fsci_stats::qmc::SobolSampler;

fn main() {
    // 2-dimensional digital-shifted Sobol sampler (dimensions 1..=32 are supported;
    // HaltonSampler and LatinHypercubeSampler are unrestricted).
    let mut sobol = SobolSampler::with_digital_shift(2, /*seed=*/ 7).expect("build");
    println!("starting index = {}", sobol.next_index());
}
```

### Numerical Catalog by Domain

A function-level companion to the recipes table, handy when you are searching for "does FrankenSciPy have X?" and want to grep for the right name.

#### `fsci-linalg` public surface (selected)

```text
solve, solve_triangular, solve_banded, solveh_banded, solve_toeplitz, solve_circulant,
lstsq, pinv, inv, det, slogdet, norm, matrix_rank, matrix_power, signm,
lu, lu_factor, lu_solve,
qr, qr_insert, qr_delete, qr_update,
cholesky, cho_solve, cho_factor, ldl,
svd, svdvals,
eig, eigh, eig_banded, eigh_tridiagonal, eigvals, eigvalsh,
schur, hessenberg, qz,
expm, logm, sqrtm, funm,
solve_sylvester, solve_lyapunov, solve_continuous_are, solve_discrete_are,
solve_continuous_are_generalized, solve_discrete_are_generalized,
solve_continuous_lyapunov, solve_discrete_lyapunov,
orth, null_space, subspace_angles, polar,
block_diag, bmat, vstack, hstack,
leslie, pascal, vander, hankel, toeplitz, circulant, dft, helmert, hilbert,
random_spd, random_matrix, mat_allclose,
solve_with_casp, solve_with_audit, lstsq_with_casp, …
```

The generalized Riccati solvers accept an optional descriptor matrix `E` and
state–control cross term `S`, matching the real-valued `e`/`s` inputs of SciPy's
continuous and discrete algebraic Riccati solvers. They retain `E` in an extended
Hamiltonian or symplectic pencil, use QR deflation and ordered QZ, and verify the
original equation and generalized closed-loop poles before returning a solution.
`None` selects an identity descriptor or zero cross term. The discrete solver
also accepts singular `R` when the resulting feedback matrix is nonsingular.
This generalized path uses an unbalanced pencil; ill-conditioned problems that
fail the residual or stability check return an error.

#### `fsci-sparse` public surface (selected)

```text
Formats: CsrMatrix, CscMatrix, CooMatrix, BsrMatrix, DiaMatrix, DokMatrix, LilMatrix,
         eye, eye_rectangular, diags, kron, kronsum,
         vstack, hstack, block_diag, stack, bmat,

Direct:  spsolve, spsolve_triangular, splu, splu_native, spilu, splu_solve,
         splu_solve_transpose, splu_solve_many, splu_solve_transpose_many,

Krylov:  cg, pcg, bicg, bicgstab, cgs, gmres, lgmres, qmr, minres, lsqr, lsmr,

Spectral: eigs, eigsh, svds,

Graph:   dijkstra, bellman_ford, floyd_warshall, shortest_path,
         connected_components, strongly_connected_components,
         minimum_spanning_tree, breadth_first_order, depth_first_order,
         reverse_cuthill_mckee, laplacian, normalized_laplacian,
         pagerank, betweenness_centrality, eigenvector_centrality,
         clustering_coefficient, graph_diameter, eccentricity,

Misc:    sparse_density, sparse_frobenius_inner, frobenius_norm,
         reorder, permute, prune, sort_indices, sum_duplicates, …
```

`splu_native(A, LuOptions { ordering: PermutationOrdering::Colamd, .. })`
applies COLAMD and the column elimination-tree postorder at every matrix size.
The column permutation is independent of numerical row pivoting, including for
transposed and multiple-RHS solves. `native_permutations()` exposes the applied
row and column gather maps: `L*U[i,j] = A[row_map[i], column_map[j]]`.
`native_factor_nonzeros()` reports the stored L/U entries, including L's implicit
unit diagonal. These diagnostics return `None` for dense and spectral factors.

The adaptive `splu` entry point can still select a dense or spectral solver;
`backend_used` and `ordering_used` report that route and its actual ordering.
Native reverse Cuthill–McKee, AMD and minimum-degree routes retain their symmetric
row/column reordering. On native LU, `MmdAta` still substitutes the `A+Aᵀ`
minimum-degree objective and reports `MmdAtPlusA`. The ILU route has its own
column-ordering contract and retains its existing COLAMD behavior.

`gmres_with_options(A, b, GmresOptions { restart, rtol, atol, max_cycles, x0, .. })`
accepts any `LinearOperator`, including CSR and matrix-free operators. It accepts
a solution only when `||b - A*x|| <= max(rtol * ||b||, atol)`. Increase `restart`
when the default 20-direction subspace stagnates; larger subspaces require
`O(n * restart)` working memory. `max_cycles` counts restarts while the result's
`iterations` counts inner Arnoldi steps. `gmres_preconditioned_with_options`
accepts a fallible inverse-preconditioner callback and applies the same stopping
rule to the original system, even when the preconditioner scales its residual.

#### `fsci-opt` public surface (selected)

The top-level re-exports for direct method calls live on the bare algorithm
name (no `minimize_` prefix). Other methods are reachable through the
`minimize(method, …)` dispatch entry point.

```text
Unconstrained (re-exported direct): bfgs, cg_pr_plus, nelder_mead, powell,
                                    lbfgsb, newton_cg, trust_exact, trust_krylov,

Via minimize(method, …) dispatch:   nelder_mead, bfgs, cg, powell, lbfgsb,
                                    newton_cg, tnc, slsqp, trust_exact,
                                    trust_krylov, trust_constr, cobyla (with
                                    trust_ncg and dogleg, the 14 OptimizeMethod
                                    variants; constraints route to slsqp; slsqp,
                                    trust_constr and cobyla honour bounds and
                                    constraints)
Plus:  minimize, minimize_with_audit, minimize_with_casp_portfolio,
       minimize_with_casp_portfolio_and_audit, select_minimize_method, cobyla /
       fmin_cobyla (SciPy's fmin_cobyla on the same COBYLA),
       minimize_scalar (brent, bounded, golden, trisection),

Roots: brentq, brenth, bisect, ridder, toms748, newton_scalar, halley, secant,
       anderson, broyden1, broyden2, fsolve, lm_root, root, root_scalar,

Curve fitting: curve_fit (TRF/Dogbox underdetermined fits and SVD covariance),
               least_squares (TRF and Dogbox with bounds, robust losses and
               parameter scaling, or LM; dense/CSR analytic Jacobians and
               grouped sparse finite differences), nnls,
               isotonic_regression,

Global:        differential_evolution, dual_annealing, basinhopping, shgo, brute,
               pso,

LP / MILP:     linprog (bounded revised simplex + Mehrotra IPM, with marginals),
               milp (best-bound search, global lower bound, optimality gaps),

Other:         linear_sum_assignment (Jonker-Volgenant), bracket,
               line_search_wolfe1, line_search_wolfe2, validate_wolfe_params,
               projected_gradient_descent, augmented_lagrangian,
               simulated_annealing, …
```

##### Mixed-integer optimality gaps

`milp` keeps a feasible incumbent and a global lower bound across its pending
branch-and-bound subproblems. `MilpResult::mip_dual_bound` and `mip_gap` remain
available when `max_nodes` or an LP iteration limit interrupts the search.
`MilpOptions::mip_rel_gap` and `mip_abs_gap` permit stopping at a requested
relative or absolute objective gap; both default to zero. Status 0 means the
requested gap was met, subject to the underlying LP feasibility tolerances.

Without an incumbent, `x` is empty and `fun` is NaN. An unavailable lower bound
is negative infinity. A zero incumbent objective has an infinite relative gap
unless its lower bound is also zero; use the absolute gap for that case.
An unbounded continuous relaxation triggers a mixed-integer feasibility search
before an unbounded result is reported.

##### Differential evolution with a supplied population

`differential_evolution` supports the `Best1`, `Rand1`, `RandToBest1`,
`CurrentToBest1`, `Best2` and `Rand2` strategy families, each with `Bin`
(binomial) or `Exp` (contiguous, wrapping) crossover. `mutation_dither` draws
one mutation factor per generation and shares it across that generation's
candidates; the example uses factors in `[0.5, 1.0)`.

```rust
use fsci_opt::{differential_evolution, DeStrategy, DifferentialEvolutionOptions};

let population = vec![
    vec![-4.0, -3.0], vec![-2.0, 3.0], vec![0.0, -4.0],
    vec![2.0, 1.0], vec![4.0, 4.0], vec![1.0, -2.0],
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
).expect("valid differential-evolution inputs");
println!("x = {:?}, success = {}, status = {:?}",
    result.x, result.success, result.status);
```

Supplied rows are in parameter units, clipped to the bounds, and override
`popsize`; provide at least five finite rows, or six for either `Rand2`
strategy. The bounded warm start `x0` replaces the first row before evaluation.
Without a supplied population, initialization is uniform random. No local
polishing is performed. Inspect `success` and `status` when the budget ends;
`maxiter = 0` evaluates only the initial population and returns its best member
with `nit = 0`, `success = false` and `MaxIterations`.

##### Simplicial global optimization

`shgo_with_options` selects local starts from the minima of a Freudenthal
simplicial grid and can refine that grid while reusing sampled values. It
returns the distinct converged local minima in `xl`/`funl`, together with
sampling and local-solver evaluation counts. `ShgoOptions::constraints` accepts
the same equality and inequality callbacks as `minimize`, using SLSQP for
constrained local searches. Unconstrained local searches use L-BFGS-B.

Explicit sample, edge, objective-evaluation and local-search budgets bound the
work. A completed run requires converged feasible local solves; interrupted
runs retain their best feasible point with `success=false`. Grid size grows
exponentially with dimension, and oversized requests are rejected before
calling the objective. Finite sampling cannot certify that an arbitrary
black-box function has no narrower unsampled minimum.

##### Dense, sparse and matrix-free bounded linear least squares

`lsq_linear_with_options` solves `min 0.5 * ||A*x - b||²` with lower and upper
bounds using linear TRF. It accepts `LeastSquaresMatrix::Dense`,
`LeastSquaresMatrix::Sparse`, and `LeastSquaresMatrix::from_operator`.
The default `LinearLeastSquaresSolver::Auto` chooses a direct, rank-revealing
SVD for dense input and LSMR for sparse or matrix-free input. Explicit `Exact`
and `Lsmr` choices are also available through `LinearLeastSquaresOptions::solver`.
The direct path solves the original and augmented matrices without forming
normal equations, preserving weak but identifiable dense singular directions.
The sparse and matrix-free paths preserve products throughout scaling,
regularization and reflected steps; they do not construct a dense design matrix.
Operators must supply both forward and transpose products.

```rust
use fsci_opt::{LeastSquaresMatrix, LinearLeastSquaresOptions, lsq_linear_with_options};
use fsci_sparse::{CsrMatrix, Shape2D};

fn main() -> Result<(), Box<dyn std::error::Error>> {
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
    println!("x = {:?}, active bounds = {:?}", fit.x, fit.active_mask);
    Ok(())
}
```

The result includes residuals, cost, gradient, scaled optimality, active bounds,
iteration count and the initial solve's diagnostics. Match `unbounded_sol` on
`LinearLeastSquaresUnboundedResult::Exact` for the minimum-norm solution, rank
and singular values, or `Lsmr` for iterative stopping and condition estimates.
`unbounded_sol.solution()` provides the initial solution for either backend.
Inspect `success` and `status`: a feasible point alone does not certify
convergence, and exhausted budgets are reported explicitly. Bounds can be
infinite but must be strictly ordered.

For LSMR, `lsmr_tol=None` uses `0.01 * tol`; a positive fixed inner tolerance
is also available. `lsq_linear_with_auto_lsmr` adapts the inner tolerance and
selects LSMR even for dense input. Exact solves reject sparse/operator input
and explicit LSMR-only controls. The direct SVD uses machine epsilon for the
initial relative rank cutoff; bounded subproblems use
`epsilon * max(rows, columns)`. Its iteration counts need not equal SciPy's
QR-based exact backend. The existing `lsq_linear` entry point supplies dense
BVLS fitting through the same direct minimum-norm factorization.

##### Sparse nonlinear least squares

For a residual model with sparse dependencies, pass a `JacobianSparsity` through
`LeastSquaresOptions::jac_sparsity`. Each row lists the parameters that can affect
that residual. The pattern must include every possible nonzero throughout the
solve. Columns with disjoint row supports are differentiated together: each color
uses one residual call for two-point differences or two calls for three-point
differences, including one-sided stencils near bounds.

```rust
use fsci_opt::{JacobianSparsity, LeastSquaresOptions, least_squares};

fn main() {
    // Three independent residuals: all three columns share one color.
    let sparsity = JacobianSparsity::from_rows(
        vec![vec![0], vec![1], vec![2]],
        3,
    ).expect("valid dependency pattern");
    assert_eq!(sparsity.color_count(), 1);

    let result = least_squares(
        |x| vec![x[0] * x[0] - 1.0, x[1] * x[1] - 4.0, x[2] * x[2] - 9.0],
        &[0.5, 1.0, 1.5],
        LeastSquaresOptions {
            jac_sparsity: Some(sparsity),
            ..Default::default()
        },
    ).expect("fit");
    assert!(result.success);
    assert!(result.jac.as_sparse().is_some());
    println!("parameters = {:?}", result.x); // approximately [1, 2, 3]
}
```

If derivatives are available, `LeastSquaresJacobian::new_sparse` accepts a
callback returning `fsci_sparse::CsrMatrix`; `new` accepts dense rows. Analytic
callbacks take precedence over a numerical sparsity hint. Sparse rows are sorted
and duplicate entries summed before use. The default `TrustRegionSolver::Auto`
selects Exact for a dense Jacobian and LSMR for a sparse one. TRF and Dogbox retain
CSR storage through robust-loss scaling, parameter scaling, active bounds, and
linear subproblems. Explicit Exact and LM require dense Jacobians.

**Result migration:** `LeastSquaresResult::jac` is now `LeastSquaresMatrix`, with
`Dense` and `Sparse` variants. Use `as_dense()` or `as_sparse()` to borrow its
storage, or `to_dense()` to request a dense copy explicitly.

`curve_fit` still returns a dense parameter covariance matrix and materializes
the fitted Jacobian for that covariance calculation. Diagonal measurement weights
preserve sparse derivatives. A full observation covariance mixes residual rows:
its Cholesky whitening expands numerical sparsity dependencies and converts an
analytic sparse Jacobian to dense storage. Use `least_squares` directly when the
entire fitting path must avoid dense Jacobian allocation.

##### Caller-defined robust losses

Set `LeastSquaresOptions::custom_loss` to a `LeastSquaresLoss::new` callback
to supply a loss beyond the built-in families or use different losses for
observations and regularization residuals. The callback receives the vector
`z = (residual / f_scale)^2` and returns three equally sized rows containing
`rho(z)`, `rho'(z)`, and `rho''(z)`. Leave the built-in `loss` set to `Linear`;
the solver applies `f_scale` to the returned values and derivatives.

TRF and Dogbox support these callbacks with dense, CSR, or matrix-free
Jacobians, including through `curve_fit` and batched fits. Use
`LeastSquaresLoss::new_fallible` when the callback needs to return an
`OptError`. Callback errors and invalid row shapes or nonfinite values stop
the solve. LM rejects custom losses. The callback is shared across batched
fits, so captured state must support concurrent calls.

#### Digital IIR design from passband and stopband specifications

`fsci_signal::iirdesign` accepts scalar edges for low-pass/high-pass filters or
two-element arrays for band-pass/band-stop filters. Frequencies are normalized
to Nyquist and must lie strictly between zero and one. Butterworth, Chebyshev I,
Chebyshev II, and elliptic designs select their order from the requested losses:

```rust
use fsci_signal::{IirFamily, iirdesign};

let bandpass = iirdesign(
    [0.2, 0.5], // Passband edges.
    [0.1, 0.6], // Stopband edges surrounding the passband.
    1.0,        // Maximum passband loss, dB.
    40.0,       // Minimum stopband attenuation, dB.
    IirFamily::Elliptic,
)?;
// bandpass.b and bandpass.a are the transfer-function coefficients.
```

Place the stopband inside the passband to request a band-stop filter. The
`buttord_band`, `cheb1ord_band`, `cheb2ord_band`, and `ellipord_band` helpers return
the prototype order and both critical frequencies separately; a band filter has
twice the prototype's number of poles. Band-stop design optimizes both passband
edges before selecting the order. Crossed/equal edges, nonfinite values, and
unrepresentable loss specifications return `SignalError`.

#### `fsci-integrate` public surface (selected)

```text
IVP:  solve_ivp (Rk23, Rk45, Dop853, Bdf, Radau, Lsoda),
      solve_ivp_with_audit, try_solve_ivp, try_solve_ivp_with_audit,
      OdeSolution, EventSpec / EventFn,
      odeint,

BVP:  solve_bvp,

Quad: quad (QUADPACK qagse/qagie), quad_points (qagpe), quad_full_output,
      quad_weighted (cos/sin/alg*/cauchy weights: qawoe/qawfe/qawse/qawce),
      quad_inf, quad_neg_inf, quad_full_inf, quad_vec,
      quad_explain, dblquad, dblquad_rect, tplquad, tplquad_rect, nquad,
      fixed_quad, gauss_legendre, gauss_kronrod_quad, newton_cotes, newton_cotes_quad,
      cubature, cubature_scalar, line_integral,

Romberg: romb, romb_func, romberg, trapezoid, trapezoid_uniform, trapezoid_irregular,
         trapezoid_richardson, simpson, simpson_uniform, simpson_irregular,
         cumulative_simpson, cumulative_trapezoid, cumulative_trapezoid_uniform,
         cumulative_trapezoid_initial,

Stochastic: monte_carlo_integrate, qmc_quad,
```

Use `try_solve_ivp` when a right-hand-side evaluation can fail, for example when
it calls another scientific solver. Its callback returns
`Result<Vec<f64>, IntegrateValidationError>`; `CallbackFailed { message }` carries
a model-specific failure. All six methods return that error unchanged and stop
evaluating the model, including during initial step selection, numerical
Jacobians, implicit iterations and DOP853 dense interpolation. The audited
variant records the same request fingerprint and failure reason as the regular
solver. Event and analytic-Jacobian callbacks retain their existing contracts.

### Development Workflow

FrankenSciPy is built using a small but specific stack designed for AI-driven, multi-agent development:

| Tool | What it does |
|---|---|
| [`br` (beads_rust)](https://github.com/Dicklesworthstone/beads_rust) | Local-first issue tracker. Every TODO, defect, and roadmap item lives in `.beads/issues.jsonl` and surfaces through `br ready`, `br show <id>`, `br create`. The 4,380 closed beads (2026-09-24) are the audit trail; `CHANGELOG.md` summarizes them by domain. |
| `bv` | Graph-aware triage on top of beads. `bv --robot-triage` returns the recommended next ticket with reasons. |
| `agent-mail` | MCP messaging layer that lets multiple agents working on the repo coordinate via threaded conversations and advisory file reservations, all kept under `.agent-mail/` for auditability. |
| `rch` (Remote Compilation Helper) | Offloads `cargo build`, `cargo test`, and `cargo clippy` to a fleet of remote workers; this is how the project keeps the developer machine responsive when several agents are compiling the workspace in parallel. |
| `ubs` (Ultimate Bug Scanner) | `ubs <files>` runs a fast pre-commit lint that catches the project's recurring bug classes (unwrap panics, NaN propagation gaps, audit-emission omissions). |

The repo's [`AGENTS.md`](AGENTS.md) is the canonical guide for agents and humans alike; it spells out the conventions for branching, mode usage, beads workflow, and how to keep `main` ↔ `master` in sync.

### Reproducibility Ledger

Every release-bearing artifact in FrankenSciPy carries enough metadata to be reproduced end-to-end from a clean checkout:

1. **Source pin.** The git commit hash that produced the artifact.
2. **Toolchain pin.** The nightly Rust channel from `rust-toolchain.toml`.
3. **Oracle pin.** The exact SciPy version used to produce `oracle_capture.json` (recorded in the RaptorQ sidecar metadata).
4. **Fingerprint.** A BLAKE3 hash of a routine-specific digest of the input (for example the first 1 KiB of a matrix), recorded in every audit event.
5. **Decode proof.** A RaptorQ decode-recovery proof for the artifact. Today every committed proof exercises the same simulated case (source symbol 0 dropped and recovered from repair symbols); it shows the sidecar can reconstruct the artifact, not which symbols a real loss would need.

In practice: if a parity-report regression appears months later, the source, toolchain and SciPy pins let you rebuild the conditions that produced it. Whether a re-run from a clean checkout reproduces `parity_report.json` exactly is not yet checked by any gate.

### Project Family

FrankenSciPy is part of a deliberate family of "Franken*" projects that share the same engineering doctrine: `#![forbid(unsafe_code)]`, no tokio, audit ledgers, RaptorQ-backed artifacts, strict-vs-hardened modes, differential conformance against a legacy oracle.

| Project | Domain | Relationship |
|---|---|---|
| **[asupersync](https://github.com/Dicklesworthstone/asupersync)** | RaptorQ & async runtime | Consumed by `fsci-conformance` for RaptorQ systematic encoding and decode recovery verification |
| **[ftui](https://github.com/Dicklesworthstone/ftui)** | Terminal UI rendering | Drives the `conformance_dashboard` binary |
| **[FrankenTerm](https://github.com/Dicklesworthstone/frankenterm)** | Terminal emulator (a WezTerm fork) | Sibling project; same doctrine |
| **[FrankenSQLite](https://github.com/Dicklesworthstone/frankensqlite)** | SQLite re-implementation | Sibling project; shares the `docs/planning/SPEC_CROSSWALK_FRANKENSQLITE_TO_FRANKENSCIPY.md` doctrine alignment |
| **[FrankenLibc / FrankenFS](https://github.com/Dicklesworthstone/)** | libc + filesystem | Where the strict-vs-hardened compatibility-security model first crystallized |
| **[beads_rust (`br`)](https://github.com/Dicklesworthstone/beads_rust)** | Issue tracker | The dependency-aware ticket database used to drive work |

Reading any one of these gives you ~70% of the conventions used in the others, so an agent fluent in one ramps onto the next quickly.

### Glossary

| Term | Meaning |
|---|---|
| **CASP** | Condition-Aware Solver Portfolio. The runtime algorithm-selection engine that minimizes expected loss over a calibrated decision matrix. |
| **Loss matrix** | The 6-action × 4-state table of expected costs that drives CASP, measured by `casp_calibrate`. `SolverPortfolio::default_loss_matrix()`. |
| **Conformal calibrator** | The drift detector that watches CASP's empirical miscoverage and falls back to SVD when CASP becomes unreliable. |
| **SolveCertificate** | The synchronously-returned record of a CASP decision: action, rcond, structural evidence, posterior, expected losses, chosen loss, fallback flag. |
| **AuditEvent** | The asynchronous, forensic event written into the `SyncSharedAuditLedger`: timestamp, input fingerprint, action variant (`ModeDecision` / `BoundedRecovery` / `FailClosed` / `AlienArtifactDecision` / `CaspDecision`), outcome. |
| **Strict mode** | `RuntimeMode::Strict`: SciPy-parity behavior, no auto-repair, fail-closed on malformed input. |
| **Hardened mode** | `RuntimeMode::Hardened`: preserves the API contract, applies bounded recovery for malformed inputs, caps resource use at `HARDENED_MAX_DIM`. |
| **Conformance packet** | A `FSCI-P2C-NNN` (or legacy `P2C-NNN`) directory under `crates/fsci-conformance/fixtures/artifacts/` containing oracle captures, parity reports, RaptorQ sidecars, and per-case diffs for one slice of SciPy. |
| **Oracle** | A Python script under `crates/fsci-conformance/python_oracle/` that imports `scipy.*` and emits reference outputs for the cases in a packet. |
| **Three-lane harness** | The conformance pattern of running each packet in self-check, oracle-backed, and dispatch lanes. |
| **RaptorQ sidecar** | The systematic erasure-encoding artifact that lets a damaged conformance bundle be repaired without source regeneration; carries the decode proof. |
| **Decode proof** | The JSON artifact `parity_report.decode_proof.json` recording a simulated loss (source symbol 0) and its recovery from repair symbols, showing the sidecar can reconstruct the artifact. |
| **Mode-split** | The discipline of having every CASP-participating routine accept a `RuntimeMode` so callers can pick strict vs hardened semantics per call. |
| **Fail-closed** | Refusing to produce a result when input violates an invariant, emitting a `FailClosed` audit event with the reason. |
| **Bounded recovery** | An explicit, audit-logged adjustment of an input instead of a rejection (for example clamping an out-of-range argument), emitted as a `BoundedRecovery` event. Only a few routines do this; most Hardened-mode paths reject instead. |
| **Beads** | The local-first issue tracker (`.beads/issues.jsonl`) accessed via `br` / `bv`. |
| **Alien-artifact decision** | A reified high-stakes decision that escapes the normal CASP flow (e.g., a routine that must contact an external oracle); recorded as a first-class audit-event variant. |

---

## Motivation, Policies, and Distributions

Background and reference material: motivation, when to reach for FrankenSciPy (and when not to), the tolerance policy, the error model, the engineering invariants the project commits to, real case studies of bugs the conformance harness has caught, a compendium of supported distributions, a migration guide from `scipy.*` Python code, and a short bibliography of the literature that shaped the design.

### Motivation

The original SciPy is one of the most successful scientific software projects ever written. The Python+C+Fortran architecture got the world enormously far. But three pressures have been accumulating for the last decade and don't have a clean answer inside the original stack:

1. **Numerical code is now embedded in *services*, not just notebooks.** A modern data pipeline calls a hypothesis test inside a request handler; an agent system calls an optimizer from a loop that has to be cancel-correct; a billing system has a Monte Carlo VaR estimate sitting behind a 50 ms tail-latency SLO. In all of these, Python's GIL, garbage collector, and import-time footprint are showstoppers.
2. **Numerical correctness deserves audit trails.** When a `solve` call returns a vector, the caller has no first-class way to ask "*how* did you solve this, and on what evidence?" In production systems where ill-conditioning maps onto real money or real safety, that opacity is unacceptable.
3. **The supply chain wants memory safety.** Wrapping LAPACK is convenient. It also means every numerical kernel ultimately depends on a C/Fortran call surface that has demonstrable use-after-free history, no thread-safety guarantees from the language, and no easy path to formal verification.

FrankenSciPy is the answer to those three pressures as a single coherent system, not a partial fix for any one of them. Rust gives us (1) and (3) for free. CASP, the audit ledger, and the conformance harness give us (2) as a first-class API.

### When to reach for FrankenSciPy (and when not to)

**Reach for it when:**

- You are writing a long-running service in Rust that needs numerical kernels and you do not want to embed Python.
- You need to *prove* (in a postmortem, an audit, or a regulator's report) which algorithm produced a numerical result and why.
- You need to drop a numerical routine into a memory-constrained, supply-chain-strict, or WebAssembly environment.
- You want a synchronous, deterministic SciPy-shape API surface free of `tokio` and its transitive ecosystem, with RaptorQ artifact durability via `asupersync`.
- You are building an agentic system that needs numerical kernels alongside per-decision audit ledgers.

**Don't reach for it when:**

- You are doing interactive data analysis in a notebook; SciPy + matplotlib + pandas is still the right stack.
- You need a routine that lives outside the 750+ FrankenSciPy already covers and you can't wait for it to land. (Run `cargo doc -p <crate>` to confirm; file a beads issue if you find a gap that matters to you.)
- You need GPU or distributed-cluster execution. Single-process CPU is the current scope.
- You are willing to wrap LAPACK directly and don't need `#![forbid(unsafe_code)]`. Then `ndarray-linalg` plus `nalgebra` will give you better large-matrix throughput.

### Tolerance Policy

Every routine in scope has an explicit tolerance contract. The contract has the form `(rule, magnitude)`:

| Rule | Default magnitude | Where it applies |
|---|---|---|
| `abs ≤ atol` | `atol = 1e-12` | Closed-form algebraic formulas (e.g. `gamma(5) == 24`) |
| `abs ≤ atol` | `atol = 1e-10` | Carlson elliptic family, Bessel functions on the principal branch, orthogonal polynomial evaluations |
| `rel ≤ rtol` | `rtol = 1e-8` | Distribution PDF/CDF/PPF round-trips, hypothesis-test statistics, descriptive statistics |
| `rel ≤ rtol` | `rtol = 1e-6` | Iterative solvers' final residual, optimizer convergence, ODE step error |
| `rel ≤ rtol` | `rtol = 1e-4` | Numerical-Simpson-fallback distribution moments (`entropy`, higher cumulants for fat-tailed families) |
| `bounded f64` | `≤ HARDENED_MAX_DIM` | Hardened-mode dimension cap |

These are the prevailing tolerance bands across the conformance harness; the literal per-routine tolerances are encoded in the differential test cases themselves (each packet's harness names the `atol` / `rtol` for the diff). The `tolerance_lint` binary (CI gate G9) ratchets the aggregated picture so a contributor cannot loosen a tolerance without an explicit governance change.

### Error Model

Every domain crate exposes a tagged error enum with no panicking constructors:

| Crate | Error type | Representative variants |
|---|---|---|
| `fsci-linalg` | `LinalgError` | `ExpectedSquareMatrix`, `IncompatibleShapes { a_shape, b_len }`, `NonFiniteInput`, `SingularMatrix`, `ConvergenceFailure { detail }`, `ConditionTooHigh { rcond, threshold }`, `ResourceExhausted { detail }`, `PolicyRejected { reason }`, `InvalidArgument { detail }` |
| `fsci-sparse` | `SparseError` | `InvalidShape { message }`, `IncompatibleShape { message }`, `InvalidArgument { message }` |
| `fsci-opt` | `OptError` | `InvalidArgument { detail }`, `InvalidBounds { detail }`, `SignChangeRequired { detail }`, `NonFiniteInput { detail }`, `EvaluationBudgetExceeded { detail }`, `NotImplemented { detail }` |
| `fsci-integrate` | `IntegrateValidationError` + `BvpError` | shape/dimension validators; `BvpError::InvalidArgument` for inputs SciPy's `solve_bvp` rejects (BVP non-convergence is a `status`, not an error) |
| `fsci-fft` | `FftError` | `InvalidShape`, `InvalidWorkers`, `LengthMismatch`, `NonFiniteInput`, `NonPositiveSampleSpacing` |
| `fsci-special` | `SpecialError` | domain/argument validation |
| `fsci-stats` | `StatsError` + `FitError` | `StatsError::InvalidArgument`, `FitError::NotImplemented { detail }` |
| `fsci-spatial` | `SpatialError` | `EmptyData`, `DimensionMismatch { expected, actual }`, `InvalidArgument(String)` |
| `fsci-signal` | `SignalError` | filter-design and frequency-warping validation |
| `fsci-cluster` | `ClusterError` | clustering-input validation |
| `fsci-interpolate` | `InterpError` | interpolation-input validation |

The remaining crates (`fsci-arrayapi`, `fsci-constants`, `fsci-datasets`,
`fsci-ndimage`, `fsci-io`, `fsci-odr`) define their own error enums where
needed. Not every API in those crates returns `Result`; pure-data crates
like `fsci-constants` and `fsci-datasets` mostly expose infallible accessors.

The shared rules:

1. **`derive(thiserror::Error)` everywhere.** The display message is meant to be human-readable; the variant tag is meant to be machine-matchable.
2. **No panicking constructors on user-facing public APIs.** Distributions are the documented exception: `BetaDist::new(a, b)` panics on bad input because the type's safety invariant is enforced at construction. The `Distribution::fit` default also panics with `FitError::NotImplemented` for distributions that have no override; use the non-panicking `try_fit(&data)` companion (returns `Result<Self, FitError>`) if you cannot guarantee the call site has a fittable distribution.
3. **Fail-closed in Strict mode.** Errors are not retried, not silently downgraded to warnings, and not auto-repaired.
4. **Audit events on every fail-closed.** The error returned to the caller is *also* recorded in the audit ledger as a `FailClosed` event with the input fingerprint and the reason string.

### Engineering Invariants

Eleven invariants that the workspace commits to and the CI gates enforce:

1. **`#![forbid(unsafe_code)]`** at the workspace root (`Cargo.toml [workspace.lints.rust]`); no unsafe blocks anywhere in `crates/`.
2. **No tokio.** `cargo tree -i tokio` returns empty. The same applies to `hyper`, `reqwest`, `axum`, `tower` (tokio adapter), `async-std`, `smol`.
3. **Rust 2024 edition, nightly toolchain**, pinned via `rust-toolchain.toml`.
4. **`cargo fmt --check`** passes on every commit.
5. **`cargo clippy --workspace --all-targets -- -D warnings`** passes; pedantic + nursery lints are enforced.
6. **`cargo doc` is kept warning-free by convention** (math notation and generic parameters in doc comments are backtick-wrapped); it is not a CI gate today.
7. **No tolerance contract is ever loosened.** CI gate G9 (`tolerance_lint`) fails the build on weakening — the `FSCI-P2C-*.json` fixture cases via a monotone violation threshold, and every `tests/diff_*.rs` harness tolerance (`const *_TOL: f64` plus bare `<= <literal>` comparisons) against the committed `fixtures/tolerance_baseline.json`: a loosened value, an unanchored contract, or a stale baseline entry is a hard failure, and `--write-baseline` refuses to adopt loosened values so a loosening can only land as a hand-edited baseline reviewers can grep for (frankenscipy-6a5s9).
8. **No schema is ever broken silently.** CI gate G7 validates the three contract schemas against every packet.
9. **No artifact ships without a RaptorQ sidecar.** CI gate G8 verifies the decode proof.
10. **Every fix-closed defect has a beads issue.** The open numerical defects listed in **Limitations** are each a live bead; the three signal defects that used to be listed there closed on 2026-05-20.
11. **`main` and `master` stay in sync.** `master` exists only for legacy URL compatibility; every push to `main` is also pushed to `master`.

### Case Studies: Bugs the Harness Has Caught

Three representative bugs. Two are preserved as inline `br-<id>` notes in the source (grep the id; line numbers rot); the third's kernel has since been replaced:

#### `eigsh` on the path Laplacian (the original power-iteration kernel)

Power iteration is mathematically guaranteed to find the dominant eigenvalue *only when the initial vector has nonzero projection onto its eigenvector*. The constant vector `[1/√n, …, 1/√n]`, a natural default, is orthogonal to every alternating-sign mode. On a path-Laplacian matrix the dominant eigenvector is exactly such an alternating-sign mode, so the iteration silently converged to the *wrong* eigenvalue. The fix at the time replaced the constant seed with a deterministic pseudo-random vector. The power-iteration kernel was later replaced by Lanczos through the shared Krylov/Arnoldi solver (see **Numerical Recipes**), which does not have this failure mode; the inline note went with it.

#### `br-iq1e`: counting-before-breakdown in LGMRES inner loop

Augmented-Krylov GMRES has a "lucky breakdown" exit when the residual collapses to numerical zero. The pre-fix code decremented `k` after breaking, which made the outer loop see `k = 0` and treat the inner result as never having advanced. On identity-like operators this manifested as an infinite spin. The fix increments `k` *before* the breakdown branch so the outer loop always sees the progress that was made. The `// br-iq1e:` comment sits on that increment in `crates/fsci-sparse/src/linalg.rs`.

#### `br-nknp`: Mann-Whitney-U tie correction

The Mann-Whitney `U` test uses a normal approximation for large `n` whose standard deviation must be tie-corrected when the combined sample has repeated values. The pre-fix code dropped the tie correction, which made `p`-values systematically too small on discrete or rounded data. Cross-checked against `scipy.stats.mannwhitneyu` in the conformance harness, the difference is invisible on continuous data and obvious on integer-valued samples. The three `br-nknp` comments in `crates/fsci-stats/src/lib.rs` mark the sigma correction and the continuity-corrected two-sided branch.

Each case study has a parity test in `fsci-conformance` that would fail again if the regression returned. These are the kinds of bugs the conformance harness exists for: subtle, mathematically-grounded, easily-shipped-without-noticing.

### Distribution Compendium

A condensed list of every distribution in `fsci-stats` with its parameter convention. Use `cargo doc -p fsci-stats` for the full API surface and the formulas behind `pdf` / `cdf` / `ppf`.

#### Continuous, single-parameter

| Type | Parameters | Support |
|---|---|---|
| `Normal` | `loc`, `scale` | ℝ |
| `Uniform` | `loc`, `scale` | `[loc, loc+scale]` |
| `Exponential` | `scale` | `[0, ∞)` |
| `Cauchy` | `loc`, `scale` | ℝ |
| `Laplace` | `loc`, `scale` | ℝ |
| `Logistic` | `loc`, `scale` | ℝ |
| `Gumbel` / `GumbelLeft` | `loc`, `scale` | ℝ |
| `Pareto` | `b`, `loc`, `scale` | `[loc+scale, ∞)` |
| `Rayleigh` | `loc`, `scale` | `[loc, ∞)` |
| `Maxwell` | `loc`, `scale` | `[loc, ∞)` |
| `HalfNormal` / `HalfCauchy` / `HalfLogistic` | shape-free unit struct | `[0, ∞)` |
| `Arcsine` / `Semicircular` / `CosineDistribution` / `Anglit` / `HypSecant` | shape-free | bounded or ℝ |

#### Continuous, multi-parameter

| Type | Parameters | Notes |
|---|---|---|
| `BetaDist` | `a > 0`, `b > 0` | Support `[0, 1]` |
| `BetaPrime` | `a`, `b` | Support `[0, ∞)` |
| `Gamma` / `InverseGamma` / `Erlang` | `shape`, `scale` | |
| `ChiSquared` / `Chi` | `df` | |
| `FDistribution` | `dfn`, `dfd` | |
| `StudentT` / `NoncentralT` | `df`, optional `nc` | |
| `Weibull` (`WeibullMin` / `WeibullMax` / `FrechetR`) | `c`, `loc`, `scale` | |
| `Lognormal` / `Loglogistic` (`Fisk`) | `shape`, `loc`, `scale` | |
| `LogLaplace` | `c`, `loc`, `scale` | |
| `LogGamma` | `c`, `loc`, `scale` | |
| `GenLogistic` / `GenNorm` / `HalfGenNorm` / `GenHalfLogistic` | `c`, `loc`, `scale` | |
| `GenExtreme` / `GenPareto` | `shape`, `loc`, `scale` | |
| `Burr` (Type III), `Burr12` | `c`, `d`, `loc`, `scale` | |
| `Mielke` | `k`, `s`, `loc`, `scale` | |
| `Kappa3` / `Kappa4` | shape parameters | |
| `PowerLognorm` / `PowerLaw` / `PowerNorm` | `c`, ... | |
| `Trapezoid` / `Triangular` | corner parameters | |
| `TukeyLambda` | `lam` | |
| `Bradford` | `c`, `loc`, `scale` | |
| `Nakagami` | `nu`, `loc`, `scale` | |
| `Moyal` | `loc`, `scale` | |
| `LaplaceAsymmetric` | `kappa`, `loc`, `scale` | |
| `SkewNorm` / `SkewCauchy` / `WrapCauchy` | `a`, `loc`, `scale` | |
| `IrwinHall` | `n` | sum of `n` Uniform(0,1) |
| `JohnsonSU` / `JohnsonSB` | `a`, `b`, `loc`, `scale` | |
| `RDist` | `c` | symmetric beta |
| `Pearson3` | `skew` | standardized at location zero and scale one; use `LocationScale` for an affine model |
| `ExponNorm` | `K`, `loc`, `scale` | normal + exponential convolution |
| `ExponWeibull` / `ExponPow` | `a`, `c`, `loc`, `scale` | |
| `FatigueLife` (Birnbaum-Saunders) | `c`, `loc`, `scale` | |
| `InverseGaussian` (Wald) | `mu`, `loc`, `scale` | |
| `RecipInvGauss` | `mu`, `loc`, `scale` | |
| `FoldedNormal` / `FoldedCauchy` | `c`, `loc`, `scale` | |
| `Levy` / `LevyLeft` | `loc`, `scale` | stable α = ½ |
| `Alpha` | `a`, `loc`, `scale` | |
| `Loguniform` (Reciprocal) | `a`, `b`, `loc`, `scale` | |
| `Gompertz` | `c`, `loc`, `scale` | |
| `Lomax` | `c`, `loc`, `scale` | Pareto II |
| `TruncNormal` / `TruncExpon` / `TruncPareto` / `TruncWeibullMin` | truncation endpoints + shape | |
| `VonMises` | `kappa`, `loc` | circular |
| `Rice` | `b`, `loc`, `scale` | |
| `Argus` | `chi`, `loc`, `scale` | |
| `CrystalBall` | `beta`, `m`, `loc`, `scale` | |
| `KsTwoBign` | shape-free | Kolmogorov-Smirnov asymptotic |
| `DoubleGamma` / `DoubleWeibull` | shape | symmetric mirror constructions |
| `Gilbrat` | shape-free | Lognormal(1, 0, 1) |

#### Discrete

| Type | Parameters | Support |
|---|---|---|
| `Bernoulli` | `p` | `{0, 1}` |
| `Binomial` | `n`, `p` | `{0, …, n}` |
| `Geometric` | `p` | `{1, 2, …}` |
| `NegBinomial` | `n`, `p` | `{0, 1, …}` |
| `Poisson` | `mu` | `{0, 1, …}` |
| `RandInt` | `low`, `high` | `{low, …, high-1}` (SciPy's `randint`) |
| `Hypergeometric` | `M`, `n`, `N` | hypergeometric population draw |
| `LogSeries` | `p` | `{1, 2, …}` |
| `Boltzmann` | `lambda`, `N` | truncated geometric on `{0, …, N-1}` |
| `Planck` | `lambda` | untruncated geometric |
| `YuleSimon` | `alpha` | `{1, 2, …}` |
| `Zipfian` | `a`, `N` | truncated Zipf on `{1, …, N}` |

Concrete continuous types implement the `ContinuousDistribution` trait and
discrete types implement `DiscreteDistribution`. Together the trait surface
exposes (provided or overridden per type) `pdf` / `pmf`, `cdf`, `sf`, `ppf`,
`isf`, `logpdf` / `logpmf`, `logcdf`, `mean`, `var`, `std`, `skewness`,
`kurtosis`, `entropy`, `rvs(n, &mut rng)`, plus `fit(&data)` (default panics
with `FitError::NotImplemented`) and the non-panicking `try_fit(&data) ->
Result<Self, FitError>`. Many types add a closed-form `mode()` accessor as
an inherent method, and several bounded-support types add a `support() ->
&[f64]` accessor.

`Cauchy::try_fit` estimates location and scale by maximum likelihood.
`NoncentralT::try_fit` estimates positive degrees of freedom and noncentrality
by likelihood with location fixed at zero and scale fixed at one; heavy-tailed
fits with degrees of freedom below two are supported. `Pearson3::try_fit`
estimates skewness under the same fixed location and scale, respecting the
sample-dependent support and considering both skew signs and the normal limit.
These fits report `FitError::NonConvergent` for an unbounded likelihood or an
unattained boundary maximum instead of returning a moment estimate. Both use
stable log densities, including near-normal shapes and tail observations.

`Kappa4::try_fit` estimates both shape parameters with location fixed at zero
and scale fixed at one, using multiple support-aware likelihood starts. A
successful result is a finite local likelihood maximum; the unrestricted family
can also have an unbounded likelihood at a moving singular endpoint. Invalid,
constant, or boundary-chasing samples return typed errors. Its `logpdf` remains
stable at zero and near-zero shapes, in extreme tails, and at support endpoints.

`ExponNorm::try_fit` estimates its positive shape with location fixed at zero
and scale fixed at one, comparing multiple likelihood basins with the normal
boundary. An unbounded likelihood or a maximum that exists only at an excluded
boundary returns `FitError::NonConvergent`. For explicit fixed or bounded
parameters, use `fit_mle`; use `fit_mle_location_scale` to fit shape parameters
together with an affine location and scale.

### Migrating from `scipy.*` Python code

The Rust API is shaped to look like SciPy when you squint. The recurring translation patterns:

| SciPy (Python) | FrankenSciPy (Rust) |
|---|---|
| `scipy.linalg.solve(A, b)` | `fsci_linalg::solve(&a, &b, SolveOptions::default())` |
| `scipy.linalg.lstsq(A, b)` | `fsci_linalg::lstsq(&a, &b, LstsqOptions::default())` |
| `scipy.linalg.eigh(A)` | `fsci_linalg::eigh(&a, DecompOptions::default())` |
| `scipy.linalg.expm(A)` | `fsci_linalg::expm(&a, DecompOptions::default())` |
| `scipy.sparse.csr_matrix((data, indices, indptr), shape)` | `fsci_sparse::CsrMatrix::from_components(Shape2D::new(m, n), data, indices, indptr, true)` |
| `scipy.sparse.linalg.cg(A, b)` | `fsci_sparse::cg(&a, &b, None, IterativeSolveOptions::default())` |
| `scipy.optimize.minimize(f, x0, method='BFGS')` | `fsci_opt::bfgs(&f, &x0, MinimizeOptions::default())` |
| `scipy.optimize.minimize(f, x0, method='L-BFGS-B', bounds=...)` | `fsci_opt::lbfgsb(&f, &x0, opts, Some(&bounds))` (`bounds: &[(Option<f64>, Option<f64>)]`) |
| `scipy.optimize.brentq(f, a, b)` | `fsci_opt::brentq(&f, (a, b), RootOptions::default())` |
| `scipy.integrate.solve_ivp(f, [t0, tf], y0, method='RK45')` | `fsci_integrate::solve_ivp(&mut f, &SolveIvpOptions { method: SolverKind::Rk45, ... })` |
| `scipy.integrate.quad(f, a, b)` | `fsci_integrate::quad(&f, a, b, QuadOptions::default())` |
| `scipy.fft.rfft(x)` | `fsci_fft::rfft(&x, &FftOptions::default())` |
| `scipy.signal.butter(N, Wn, 'bandpass')` | `fsci_signal::butter(N, &wn, FilterType::Bandpass)` |
| `scipy.signal.filtfilt(b, a, x)` | `fsci_signal::filtfilt(&b, &a, &x)` |
| `scipy.stats.norm.pdf(x, loc, scale)` | `Normal::new(loc, scale).pdf(x)` (with `fsci_stats::ContinuousDistribution` in scope) |
| `scipy.stats.ttest_ind(a, b, equal_var=False)` | `fsci_stats::ttest_ind_welch(&a, &b)` |
| `scipy.special.gamma(x)` | `fsci_special::gamma(&SpecialTensor::RealScalar(x), fsci_runtime::RuntimeMode::Strict)` returns a `SpecialResult` (`Result<SpecialTensor, SpecialError>`); scalar helpers such as `gammaln_scalar(x, mode)` return `Result<f64, SpecialError>` |
| `scipy.special.ellipk(m)` | `fsci_special::ellipk(&SpecialTensor::RealScalar(m), RuntimeMode::Strict)`, or the Carlson form `elliprf(0.0, 1.0 - m, 1.0)` |
| `scipy.spatial.KDTree(points).query(q)` | `KDTree::new(&points)?.query(&q)?` |

Three rules of thumb:

1. **Options structs replace keyword arguments.** Python's `method='BFGS', tol=1e-6` becomes a `MinimizeOptions { tol: 1e-6, ... }` literal.
2. **Outputs are typed result structs.** Where SciPy returns a tuple or a `Result` object, FrankenSciPy returns a named struct: `SolveResult`, `OptimizeResult`, `IterativeSolveResult`, `TtestResult`, `QuadResult`, etc.
3. **Caller-managed CASP portfolios and `AuditLedger` are explicit.** Plain `solve(...)`, `inv(...)`, `lstsq(...)`, and `pinv(...)` are SciPy-shaped and populate `result.certificate` via a persistent thread-local `SolverPortfolio`; reach for `solve_with_casp(...)` or `solve_with_audit(...)` when you want to supply your own `SolverPortfolio` or record into an `AuditLedger`.

### Bibliography

Numerical methods are downstream of decades of literature. The implementations in this workspace draw on:

- **Golub, G. H. & Van Loan, C. F.** *Matrix Computations* (4th ed., Johns Hopkins, 2013) — the canonical reference for LU / QR / SVD / Schur / Hessenberg and the Parlett recurrence for matrix functions.
- **Higham, N. J.** *Functions of Matrices: Theory and Computation* (SIAM, 2008) — `expm` scaling-and-squaring, `logm` inverse-scaling-and-squaring, `sqrtm` block recurrences, the Frechét derivative discussions.
- **Trefethen, L. N. & Bau, D.** *Numerical Linear Algebra* (SIAM, 1997) — pedagogical baseline; the Householder / Wilkinson-shift discussion in the eigensolver path.
- **Saad, Y.** *Iterative Methods for Sparse Linear Systems* (2nd ed., SIAM, 2003) — CG, GMRES, BiCGSTAB, LGMRES, ILU(0), preconditioning theory.
- **Hairer, E., Nørsett, S. P. & Wanner, G.** *Solving Ordinary Differential Equations I & II* (Springer, 2008/1996) — RK45 (Dormand-Prince), DOP853, BDF, Radau IIA, the `select_initial_step` heuristic.
- **Press, W. H. et al.** *Numerical Recipes* (3rd ed., Cambridge, 2007) — Gauss-Kronrod quadrature, Romberg, simulated annealing, hypothesis tests as engineering rather than statistics.
- **Carlson, B. C.** *Numerical computation of real or complex elliptic integrals* (Numer. Algorithms 10, 1995) — the symmetric-duplication recipes used by `elliprc` / `elliprf` / `elliprd` / `elliprg` / `elliprj`.
- **Cuyt, A. et al.** *Handbook of Continued Fractions for Special Functions* (Springer, 2008) — the continued-fraction branches in `hyp2f1` and the gamma family.
- **NIST Digital Library of Mathematical Functions** (DLMF, <https://dlmf.nist.gov/>) — the authoritative cross-check for special-function values, asymptotic series boundaries, and reflection formulas.
- **Vovk, V., Gammerman, A. & Shafer, G.** *Algorithmic Learning in a Random World* (Springer, 2005) — conformal prediction theory, the basis for the `ConformalCalibrator` drift gate.
- **Shokrollahi, A.** *Raptor Codes* (IEEE Trans. Information Theory 52, 2006) — the RaptorQ family used for systematic-encoding sidecars on conformance artifacts.

### Why the name "Franken"?

Because the project bolts well-understood numerical algorithms onto a Rust-native runtime. The result is recognizably SciPy-shaped on the surface, but the body underneath is entirely different. The same naming convention applies across the sibling projects (`FrankenTerm`, `FrankenSQLite`, `FrankenLibc`, `FrankenFS`) and signals the shared engineering doctrine: *clean-room reimplementation in safe Rust, with explicit modes, audit ledgers, and durable artifacts*.

---

## Trade-offs, Conventions, and Async Hosting

Additional reference material: life-of-a-bug from a contributor's seat, algorithm trade-off analysis, the coding conventions the workspace enforces, hosting FrankenSciPy in a long-running service, build-system reality, and a tour of where to read source.

### Life of a Bug, Start to Finish

When a numerical regression surfaces in this project, the path it takes is fixed and visible. Following one would-be regression from notice to landed fix:

1. **Detection.** A `diff_<family>_*` conformance test under `crates/fsci-conformance/tests/` produces a parity diff that exceeds its declared tolerance. The test prints the failing case ids (readable names chosen by the test) and writes its diff log under `fixtures/artifacts/<packet>/diff/`.
2. **Triage.** A beads issue is created (`br create --title "..." --type=bug --priority=2`). The fingerprint goes into the description; the failing test name goes into the `notes` field. If the issue blocks a roadmap item, it is linked with `br dep add`.
3. **Reproduction.** The single failing case is re-run in isolation. Because the harness is deterministic (BLAKE3-keyed plan cache, seeded RNGs and LCGs in `eigsh` and friends), reproduction is bit-for-bit and does not depend on host wall-clock or thread interleaving.
4. **Root cause.** Inspection happens in the kernel; the audit ledger from the failing call usually pinpoints the wrong-action decision or the failing recovery. The fix is required to be a root-cause fix, not a tolerance-loosening; CI gate G9 (tolerance ratchet) enforces this.
5. **Inline note.** The fix lands with an inline `// br-<id>: <one-sentence rationale>` comment at the site of the change. This rule applies to any subtle numerical fix: the `eigsh` LCG seeding, the LGMRES lucky-breakdown increment, and the Mann-Whitney tie correction (described in **Case Studies** above) all have this form.
6. **Regression test.** A new test case is added to the relevant `diff_<family>_*.rs` covering the input that originally failed; the test must fail before the fix and pass after.
7. **Conformance lane.** The full conformance harness reruns (G3 + G3b); if the SciPy oracle has moved, the oracle is re-captured and a new RaptorQ sidecar is generated.
8. **Beads close.** `br close <id> --reason "..."` then `br sync --flush-only`, then the .beads jsonl change is committed alongside the fix. The commit message includes the bead ID, so `git log --grep "br-<id>"` always finds the resolution.

Steps 1, 4, 5, and 6 are the load-bearing ones. Skipping any of them (particularly the inline note in step 5) means the next person who reads the code has no idea why the line is the way it is.

### Algorithm Trade-off Analysis

Several routines have multiple plausible kernels behind them. The choices FrankenSciPy makes are deliberate; here's the reasoning:

#### How `expm` selects Padé degree 3/5/7/9/13 with scaling-and-squaring

Following Higham (2005, *The Scaling and Squaring Method for the Matrix Exponential Revisited*, the algorithm SciPy uses), `expm` inspects the 1-norm `‖A‖_1` against Higham's thresholds $\theta_m$ for $m \in \{3, 5, 7, 9, 13\}$:

| Regime | Action | Matrix multiplies | Linear solve |
|---|---|---|---|
| `‖A‖_1 ≤ θ_m` ($m \in \{3, 5, 7, 9\}$) | Direct degree-$m$ Padé approximant $Q_m(A)^{-1} P_m(A)$ | 2–4 | 1 (`Q_m \ P_m`) |
| `‖A‖_1 > θ_9` | Scale by $2^{-s}$ with $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$, evaluate degree-13 Padé, then square $s$ times | $6 + s$ | 1 (`Q_{13} \ P_{13}`) |
| Singular/ill-conditioned $Q_m$ fallback | Truncated Taylor fallback with scaling-and-squaring | $\approx 20 + s$ | 0 |

This gives backward error $\le 2^{-53}$ across conditioning regimes while avoiding excess matrix multiplications when `‖A‖_1` is small, and retains a solve-free truncated Taylor fallback if the Padé denominator solve ever fails.

#### Why `eigsh` uses Thick-Restart Lanczos (Wu & Simon) and `eigs` uses Krylov-Schur

SciPy's `eigsh` and `eigs` wrap ARPACK's Implicitly Restarted Lanczos / Arnoldi methods. In pure `#![forbid(unsafe_code)]` Rust, FrankenSciPy uses two mathematically equivalent restarted Krylov formulations that avoid ARPACK's implicit-QR shift-bulge bookkeeping pitfalls:

| Property | ARPACK IRLM / IRAM (SciPy) | Thick-Restart Lanczos (`eigsh`) & Krylov-Schur (`eigs`) |
|---|---|---|
| Subspace size | `ncv = min(n, max(2k+1, 20))` | Same `ncv = min(n, max(2k+1, 20))` (configurable) |
| Restart mechanism | Implicit QR shifts on tridiagonal/Hessenberg projection | Thick-restart Ritz locking (Wu & Simon) for symmetric `eigsh`; Stewart Krylov-Schur Schur-reordering for general `eigs` |
| Clustered or interior spectra | Converges via restarts + shift-invert (`sigma`) | Converges via thick restarts + shift-invert (`sigma` with `splu`), generalized `M`, and `v0` |
| Convergence test | ARPACK relative residual + explicit residual check | Both ARPACK relative test and explicit `‖A v - λ M v‖` residual check |
| `#![forbid(unsafe_code)]` compatibility | Fortran FFI | 100% safe Rust |

An early prototype before the Lanczos/Krylov-Schur kernels had a constant-seed starting-vector bug on path Laplacians, documented under **Case Studies** below.

#### Why CG uses no internal restarting

GMRES restarts; CG doesn't. CG's `A`-orthogonal direction sequence enjoys a global guarantee: every direction is `A`-orthogonal to every prior one until round-off accumulates. The conventional defense is restarting; FrankenSciPy instead lets the user choose `max_iter` and reports `converged: false` on overruns. The user can re-call CG with a warm `x0`. This is simpler and matches `scipy.sparse.linalg.cg`'s behavior.

#### Why we don't FFI to BLAS

The single biggest performance win available to a Rust numerical library is to link OpenBLAS or Intel MKL via FFI. FrankenSciPy does not do this, on purpose. The full cost matrix:

| With BLAS FFI | Without (FrankenSciPy today) |
|---|---|
| Faster large dense linalg (tuned vendor kernels) | Pure-Rust kernels; see the performance table below for measured gaps |
| C/Fortran code with its own `unsafe` in the stack | `#![forbid(unsafe_code)]` in every `fsci-*` crate; the Rust dependencies (nalgebra, matrixmultiply, rayon) contain their own audited `unsafe` |
| C/Fortran build dependency | Cargo-only build |
| Vendor-specific tuning needed | Cross-platform identical behavior |
| Difficult to embed in Wasm | No C toolchain in the way, but no Wasm build exists yet and many kernels spawn threads |
| LAPACK error semantics leak through | Native Rust error types end-to-end |

nalgebra is a core dependency, not only a comparison point: LU, QR, SVD, Schur and `symmetric_eigen` come from it on many paths.

The doctrine is: never trade the safety/embedding guarantees for raw speed. If a user *needs* OpenBLAS speed on a 10⁴ × 10⁴ matrix, they should use `ndarray-linalg`. If they need a numerical kernel they can drop into a memory-safe service, FrankenSciPy is the right tool.

### Coding Conventions

The workspace enforces a small set of style and structure rules. Every contributor (and every agent) is expected to follow them; CI gates the build on most of them.

#### Source files

- **One module = one responsibility.** No "utils" or "helpers" dumping grounds; if something doesn't belong to the module it's in, it belongs in a sibling module.
- **Public re-exports at the top.** Every crate's `lib.rs` begins with `pub use` lines that name the entire intended public surface. If a symbol isn't re-exported there, it isn't part of the contract.
- **`#[must_use]` is encouraged** on fallible constructors and on result types that could be silently dropped (applied selectively today, not yet a CI-enforced contract).

#### Doc comments

- **Backtick-wrap math notation** including bracket indices (`x[k]`), interval notation (`[a, b]`), and angle-bracketed type names (`Vec<Vec<f64>>`) so rustdoc does not mistake them for HTML or broken intra-doc links.
- **Cite SciPy parity** where applicable: "Matches `scipy.linalg.solve(A, b, assume_a='gen')`" goes in the doc comment of the corresponding Rust function.
- **Reference beads IDs** for subtle behaviors: `// br-<id>: <rationale>` is mandatory on any non-obvious numerical decision.

#### Error handling

- **Result, not panic, for user input.** Constructors of types that carry a numerical invariant (`BetaDist::new(a, b)`) are the documented exception, and the panic message must name the invariant.
- **No `unwrap` in non-test code.** Use `expect` with a message naming the invariant being relied on.
- **Audit on every fail-closed.** The error returned to the caller must also be recorded in the audit ledger; the conformance harness checks this.

#### Tests

- **Inline `#[cfg(test)] mod tests`** alongside the implementation. Cross-crate integration tests live in `crates/fsci-conformance/tests/`.
- **Property tests for invariants.** When a routine has an algebraic invariant (`forward · inverse ≈ identity`, `Σ pdf ≈ cdf`), it gets a `proptest`.
- **Differential tests against SciPy** for every routine that has a SciPy counterpart. The differential test lives in `fsci-conformance` and names its tolerance explicitly.

### Hosting FrankenSciPy in a long-running async service

FrankenSciPy itself is sync; every numerical kernel returns a `Result`
synchronously. The intended integration story is:

#### 1. Run CPU-bound numerical work on a blocking worker

A request handler in your async host wraps each FrankenSciPy call in whatever
"run this synchronous code on a dedicated worker" facility your runtime
provides (`spawn_blocking` in asupersync, the equivalent in another host).
The numerical kernel itself never blocks the async reactor, and you keep all
the structured-concurrency, cancel-correctness, and timeout properties of the
host runtime.

#### 2. Carry a per-request audit ledger

`fsci_runtime::AuditLedger` is the canonical sink for `FailClosed`,
`BoundedRecovery`, `ModeDecision`, and `AlienArtifactDecision` events. The
thread-safe handle is constructed via `AuditLedger::shared()` and the type
alias `SyncSharedAuditLedger = Arc<Mutex<AuditLedger>>` lets you pass the
handle into any audit-emitting call:

```rust
use std::sync::{Arc, Mutex};
use fsci_linalg::{SolveOptions, solve_with_audit};
use fsci_runtime::{AuditLedger, RuntimeMode, SolverPortfolio};

fn solve_with_request_audit(
    a: &[Vec<f64>],
    b: &[f64],
) -> Result<Vec<f64>, fsci_linalg::LinalgError> {
    // Build a per-request audit ledger (shared = Arc<Mutex<AuditLedger>>).
    let ledger = AuditLedger::shared();
    let mut portfolio = SolverPortfolio::new(RuntimeMode::Hardened, 64);

    let result = solve_with_audit(
        a, b,
        SolveOptions::default(),
        &mut portfolio,
        &ledger,
    )?;

    // Drain the ledger and forward to your logging/SIEM/postmortem store.
    let entries = ledger.lock().expect("ledger poisoned").entries().to_vec();
    forward_to_observability(entries);

    Ok(result.x)
}
# fn forward_to_observability<T>(_: T) {}
```

This pattern is what makes FrankenSciPy genuinely auditable in production:
every request that performs a numerical operation can attach its own ledger,
and the events generated within that request are isolated from concurrent
traffic by the host's request-scoping discipline.

#### 3. Share the FFT plan cache across all requests

The FFT plan cache is process-global and concurrency-safe (`fsci-fft` uses
the bounded `CostWeightedLru` admission policy from `fsci_fft::plan`). One-off
oddly-sized FFT requests are bounded against the cache budget, so they cannot
displace plans that hot endpoints have already paid to construct.

### Build System Reality

The workspace is a Cargo workspace that uses `[workspace.dependencies]` for version coordination, but every crate opts in explicitly with `workspace = true`. No crate transitively pulls dependencies it didn't ask for. The practical consequences:

- **Per-crate `cargo build` is fast.** If you only edit `fsci-stats`, only `fsci-stats` and its transitive consumers rebuild.
- **`cargo test --workspace` builds *everything*.** This is by design: the conformance harness must see every crate.
- **Release builds are slow.** The intended release profile (per `AGENTS.md`) is `opt-level = 3`, `lto = true`, `codegen-units = 1`, `strip = true`. The `lto + codegen-units = 1` combination turns the final link into a single-threaded pass. On a high-RAM workstation a clean release build takes ~5 minutes; on a memory-constrained host it can be 15+. The root `Cargo.toml` pins this profile.
- **`cargo doc` is slow.** ~615K lines of source (including inline tests) plus all the SciPy-parity prose generates a large doc tree.

#### RCH (Remote Compilation Helper)

When the repo is under active multi-agent development, `cargo build` storms can saturate a workstation. The bundled `rch` tool offloads compilation to a fleet of remote workers transparently:

```bash
# RCH is installed at ~/.local/bin/rch and is wired into Claude Code's PreToolUse
# automatically; manual invocation looks like:
rch exec -- cargo build --release
rch exec -- cargo test --workspace
rch exec -- cargo clippy --workspace --all-targets -- -D warnings

rch doctor                    # Worker health check
rch workers probe --all       # Per-worker reachability
rch status                    # Active and queued builds
```

If RCH or its workers are unavailable, the wrapper fails open and the build runs locally. This means no critical path depends on the remote fleet.

### Reading the Source

When you open a crate's source tree the first time, the layout is intentionally flat. There are no "core" or "internal" submodules to spelunk:

```text
crates/<name>/
├── Cargo.toml
├── benches/                # criterion harnesses (where applicable)
├── src/
│   ├── lib.rs              # public re-exports + top-level module declarations
│   ├── <module>.rs         # one module per major API surface
│   ├── audit.rs            # audit-emission helpers (where applicable)
│   ├── bin/                # standalone binaries (e.g. test scripts, dashboards)
│   └── ...
└── tests/                  # cross-module integration tests for this crate
```

When you want to understand a kernel, follow this order:

1. Start at the crate's `lib.rs`. The `pub use ...` block names the public surface.
2. Jump to the named module. Each module's top doc comment is meant to be the highest-signal explanation of *what* it does.
3. For numerical correctness questions, look for an inline `// br-<id>` comment; it almost certainly contains the answer.
4. For "why this algorithm?" questions, the relevant book or paper from the **Bibliography** is the answer.
5. For "does this match SciPy?" questions, the `fsci-conformance` differential test for that routine is the answer.

The single largest file in the workspace is `crates/fsci-stats/src/lib.rs` at ~115K<!-- fact:stats_lib_lines --> lines, roughly half of it inline tests. It is intentionally not split: every distribution is defined inline so a reader can `grep -n "pub struct <Name>"` and land on the entire implementation in one place.

`fsci-special` takes the opposite approach: ~85K<!-- fact:src_lines_fsci_special --> lines of source split across ~10 modules (`gamma.rs`, `hyper.rs`, `orthopoly.rs`, `elliptic.rs`, `beta.rs`, etc.) with `lib.rs` acting as the re-export header. Use either layout when adding new content; match the existing one in the crate you're touching.

---

## Fuzz Harness, Test Anatomy, and Support

The final reference block: the fuzz harness layout, the anatomy of a conformance test, common SciPy-porting pitfalls, performance characteristics by domain, where to ask questions, and practical patterns for reading the audit ledger.

### The Fuzz Harness

`fuzz/` is a cargo-fuzz workspace (excluded from the main workspace) with **98<!-- fact:fuzz_targets --> fuzz targets** under `fuzz/fuzz_targets/`. Each target is named after the conformance packet it stresses, and each targets one class of input the routine has to be robust against:

```text
fuzz/
├── Cargo.toml
├── fuzz_targets/
│   ├── p2c002_factorizations.rs                  # LU/QR/Cholesky on adversarial dense input
│   ├── p2c002_eigvals_edges.rs                   # eigenvalue routines at the well/ill boundary
│   ├── p2c006_special_hankel_complex.rs          # Hankel functions across the complex plane
│   ├── p2c006_special_hyper_broadcast.rs         # 1F1/2F1 broadcast semantics
│   ├── p2c007_stats_hypothesis_tests.rs          # t-tests, KS, Mann-Whitney on stress inputs
│   ├── p2c007_stats_yulesimon_robustness.rs      # heavy-tail discrete distribution stability
│   ├── p2c009_signal_lfilter_equiv.rs            # SOS vs BA filter application equivalence
│   ├── p2c011_spatial_kdtree.rs                  # KDTree query under degenerate point sets
│   ├── p2c012_cluster_fcluster_bounds.rs         # hierarchical cluster cut at extreme thresholds
│   ├── p2c017_io_wav_read.rs                     # WAV header parser against malformed files
│   └── ...                                        # 86 more
├── corpus/         # accumulated fuzzer inputs that trigger interesting paths (218 files)
├── seeds/          # human-curated seed inputs (580 files)
└── artifacts/      # minimized reproducers from any crash
```

The fuzz directory holds 218<!-- fact:fuzz_corpus --> corpus files and 580<!-- fact:fuzz_seeds --> seed inputs. The nightly `fuzz_nightly.yml` GitHub Actions workflow runs the nine `p2c006_special_*` targets for 900 seconds each under ASan (cargo-fuzz's `-Zsanitizer=address`; UBSan is not reachable through `-Zsanitizer` on the pinned toolchain — an earlier `address,undefined` flag was rejected at compile time and kept the workflow red at the build step); the other 89 targets are run by hand with `cargo fuzz run <target>`. Crash reproducers land in `fuzz/artifacts/`; the `fuzz_triage` binary promotes them to regression fixtures and files `fuzz-finding` beads when run by hand, but the nightly workflow does not invoke it.

Each target uses `libfuzzer-sys` and is structured around the same three-phase pattern:

1. **Parse the fuzzer's byte stream** into a typed input (e.g., a `(matrix, rhs)` pair, a polynomial spec, a filter design parameter set).
2. **Apply a "fast reject"** that drops inputs which are uninteresting or already covered by the differential lane.
3. **Run the kernel under test** and assert the documented invariants (no panic, no NaN propagation past the documented boundary, fingerprint determinism, recovery-event symmetry between Strict and Hardened modes).

The fuzz harness has been load-bearing on three of the major bug catches landed since `fsci-sparse` was scaffolded. The LGMRES lucky-breakdown infinite loop (`br-iq1e`), the `adaptive_gk15` NaN-integrand subdivision blow-up (`br-t45u3`), and the FFT plan-cache test-race (`br-lw3rl`) all surfaced first as corpus growth or crash artifacts before being chased through the parity lanes.

### Anatomy of a Conformance Test

Each differential test file (`crates/fsci-conformance/tests/diff_<family>_<routine>.rs`) is self-contained; there is no shared case-runner API. A representative one, `diff_sparse_laplacian.rs`, has this shape:

```rust,ignore
const PACKET_ID: &str = "FSCI-P2C-007";
const ABS_TOL: f64 = 1.0e-10;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

// 1. Build the cases as a serializable query (readable case ids, inputs).
fn generate_query() -> OracleQuery { /* ... */ }

// 2. Run an inline Python script against the resolved SciPy interpreter
//    (`fsci_conformance::scipy_oracle_command()`), passing the query as JSON in an
//    environment variable and reading the results back as JSON. If SciPy is absent the
//    test skips, unless FSCI_REQUIRE_SCIPY_ORACLE is set, in which case it fails.
fn scipy_oracle_or_skip(query: &OracleQuery) -> Option<OracleResult> { /* ... */ }

#[test]
fn diff_sparse_laplacian() {
    // 3. Run the fsci routine on every case, diff against SciPy's arm, record a
    //    CaseDiff { case_id, abs_diff, pass } per case, write one DiffLog JSON to
    //    fixtures/artifacts/<PACKET_ID>/diff/<test_id>.json, then assert that every
    //    case was compared and every case passed.
}
```

The log is written once per test, pass or fail, and names each case by its readable id. The packet-level `parity_report.json` with its RaptorQ sidecar and decode proof comes from the packet runners, not from individual diff tests. A failing test prints the failing case ids and the maximum difference; the diff log holds the per-case numbers.

### Common SciPy-Porting Pitfalls

When migrating a Python codebase to FrankenSciPy, the recurring footguns:

| Pitfall | What goes wrong | The fix |
|---|---|---|
| **NumPy broadcasting expected** | Python silently broadcasts `(3,)` against `(3, 3)`; the Rust API takes explicit shapes | Reshape on the Rust side or build the matrix explicitly with `vec![vec![…]; n]` |
| **In-place mutation expected** | Python's `arr += 1` modifies in place; Rust's `Vec<f64>` requires an explicit loop or `.iter_mut()` | Use `for x in &mut v { *x += 1.0 }` |
| **Tuple-returning functions** | SciPy returns tuples, e.g. `(eigenvalues, eigenvectors)` | FrankenSciPy returns named result structs; read the field names, don't destructure positionally |
| **Implicit `equal_var=True` for t-test** | SciPy defaults to pooled-variance; FrankenSciPy splits into `ttest_ind` (pooled) vs `ttest_ind_welch` (Welch) | Pick the right function (no `equal_var` flag) |
| **`scipy.linalg.solve` accepts `assume_a='gen'/'sym'/...`** | Python keyword | Set the field: `SolveOptions { assume_a: Some(MatrixAssumption::Symmetric), ..Default::default() }` |
| **Numerical defaults differ slightly** | SciPy's `solve_ivp` default `rtol` is `1e-3`; FrankenSciPy follows the same default, but explicit tolerance always wins | Pass tolerances explicitly when porting numerical regression tests |
| **Distributions return tuples for `(loc, scale, shape)` params** | SciPy's `stats.beta.pdf(x, a, b, loc, scale)` | FrankenSciPy constructors take only shape parameters; pass `loc`/`scale` to `loc_scale_pdf` companions or shift/scale your input |
| **Iterative-solver tolerance differs** | SciPy's `cg` defaults to `1e-5`; FrankenSciPy's `IterativeSolveOptions::default().tol` is also `1e-5` but be explicit for production | Always set `tol` explicitly |
| **Random-seed semantics** | SciPy uses NumPy's RNG; FrankenSciPy uses `rand` and explicit seeds | Pass explicit `u64` seeds to `bootstrap_ci`, `SobolSampler::with_digital_shift`, etc. |
| **`scipy.fft` vs `numpy.fft`** | NumPy normalizes by `1/N` on inverse; SciPy normalizes by `1` | `FftOptions::default()` uses the SciPy convention; flip via `FftOptions::norm(...)` |
| **DCT type defaults** | SciPy's `dct` defaults to type II | FrankenSciPy follows the same default; `dct_i`, `dct_iii`, `dct_iv` are reachable directly |

### Performance Characteristics by Domain

This section reports only same-run comparisons: FrankenSciPy and live SciPy timed in one invocation on one host. The ratio is SciPy time over FrankenSciPy time, so values below 1 mean SciPy is faster. A domain with no such measurement is marked unmeasured rather than guessed. The per-kernel ledgers under `docs/` and the beads hold the individual rows, and a single scoreboard is roadmap work (bead frankenscipy-sw4p0.2).

| Domain | Same-run evidence |
|---|---|
| **Dense `eigh`, n = 768** | ≈0.28 against single-threaded SciPy (SciPy faster) |
| **Stiff ODE, dense BDF, n = 512** | ≈0.50 (SciPy faster) |
| **Sparse direct, `splu` solve stage** | ≈0.44 (SciPy faster) |
| **Sparse structural ops (e.g. COO add)** | ≈0.06 (SciPy much faster) |
| **Many vectorised batch kernels (stats, special, signal, ndimage)** | Wins recorded kernel by kernel in the bead ledgers; they are per-kernel results, not domain verdicts |
| **Dense linalg (other), iterative sparse, FFT, optimizers, distributions, QMC** | Unmeasured as a domain |

The losses listed are the current targets of the optimization loop (profile, one lever, prove behavior unchanged, re-measure). Where a gap matters for a workload, file a beads issue.

### Reading the Audit Ledger: Practical Patterns

The ledger is just a `Vec<AuditEvent>` inside an `Arc<Mutex<AuditLedger>>`. Practical recipes:

#### Pattern 1: Drain into a JSON line stream

```rust,ignore
let entries = ledger.lock().expect("poisoned").entries().to_vec();
for event in &entries {
    let line = serde_json::to_string(event).expect("serialize");
    writeln!(out, "{line}").expect("write");
}
```

`AuditEvent` implements `Serialize` / `Deserialize` with `#[serde(tag = "kind", rename_all = "snake_case")]`, so each line is a self-describing record. Pipe `out` into your observability system.

#### Pattern 2: One ledger per request

```rust,ignore
let request_ledger = AuditLedger::shared(); // a fresh ledger each call
let x = fsci_linalg::solve_with_audit(&a, &b, options, &mut portfolio, &request_ledger)?;
let events = request_ledger.lock().expect("poisoned").entries().to_vec();
```

Scope events to a request by giving the request its own ledger, or filter a shared ledger by the request's `input_fingerprint`. The fingerprint covers the routine and all of its inputs and options, so it matches that request's events and no request with different inputs.

#### Pattern 3: Count fail-closed events as a rate metric

```rust,ignore
let entries = ledger.lock().expect("poisoned").entries().to_vec();
let fail_closed_count = entries
    .iter()
    .filter(|e| matches!(e.action, AuditAction::FailClosed { .. }))
    .count();
emit_metric("frankenscipy.fail_closed.count", fail_closed_count);
```

This is the recommended sensor for "are my callers passing malformed input?". A spiking `FailClosed` rate is the signal that something upstream of FrankenSciPy is broken.

#### Pattern 4: Use `BoundedRecovery` as a regression sensor

A few routines (for example `solve_ivp_with_audit` and some special-function, spatial, cluster and I/O helpers) emit `BoundedRecovery` when they adjust an input rather than reject it; each such event means the input needed adjusting. If the rate climbs after a deploy, *something upstream changed*; usually the input distribution moved, exposing a regime the previous deploy never hit. The recovery itself is safe by design, but the rate is a leading indicator.

### Where to ask, where to file

| Need | Where |
|---|---|
| **Bug report** with a minimal reproducer | GitHub Issues on `Dicklesworthstone/frankenscipy` |
| **Numerical regression** against SciPy | Same. Include the SciPy version, the failing input, the expected and actual outputs, and the tolerance you were targeting |
| **Feature request** for an unported SciPy routine | GitHub Issues; tag with the SciPy module path (e.g. `scipy.signal.something`) |
| **Discussion of API shape** before submitting a PR | GitHub Issues. See *About Contributions* (below) for why PRs are not merged directly |
| **Security disclosure** for a numerical-stability attack | GitHub Issues, marked "security". The project takes adversarial input seriously |

The active beads tracker (`.beads/issues.jsonl`) is the internal-state-of-truth for prioritization; GitHub Issues are the *intake* channel that those agents triage from.

---

## Installation

FrankenSciPy is pre-1.0. Every `fsci-*` crate is published on crates.io at 0.5.2 (tags `v0.1.0` through `v0.5.2`); `main` moves ahead of the last release, so use a Git dependency to track it.

### Prerequisites

- **Rust 2024 edition on a nightly toolchain.** A `rust-toolchain.toml` is committed at the root and pins the channel.
- **A working `cargo`.** Nothing else is required for the pure-Rust lanes.
- *(Optional, for the SciPy-oracle conformance lane)* a Python 3.11+ interpreter with `scipy` and `numpy` installed.

### Per-crate, from crates.io

```toml
# Cargo.toml of your project
[dependencies]
fsci-linalg = "0.5"
fsci-stats  = "0.5"
```

### Per-crate, as a Git dependency (tracks `main`)

```toml
[dependencies]
fsci-linalg = { git = "https://github.com/Dicklesworthstone/frankenscipy" }
fsci-stats  = { git = "https://github.com/Dicklesworthstone/frankenscipy" }
# or pin: { git = "...", tag = "v0.5.2" } / { git = "...", rev = "<commit-sha>" }
```

### From source (workspace clone)

```bash
git clone https://github.com/Dicklesworthstone/frankenscipy
cd frankenscipy
cargo build --workspace --release
cargo test  --workspace
```

The intended release profile (per `AGENTS.md`) is performance-tuned. Add it
to a consuming workspace's `Cargo.toml` (or to your own fork's root) if you
need it:

```toml
[profile.release]
opt-level    = 3   # maximum performance
lto          = true
codegen-units = 1
strip         = true
```

### Optional: enable the SciPy oracle lane

```bash
python -m venv .venv && source .venv/bin/activate
pip install "scipy>=1.13" "numpy>=2.0"

# Then run the full oracle-backed conformance lane:
cargo test -p fsci-conformance -- --nocapture
# Then re-run the live-SciPy lane explicitly:
cargo run -p fsci-conformance --bin live_oracle_capture -- --output target/oracle.json
```

If SciPy is missing the strict requirement lanes return `PythonSciPyMissing` rather than silently passing; the optional ones write `oracle_capture.error.txt` and continue.

---

## Quick Start

```bash
# 1. Clone and build
git clone https://github.com/Dicklesworthstone/frankenscipy
cd frankenscipy
cargo build --release --workspace

# 2. Run the pure-Rust test surface (no Python required)
cargo test --workspace

# 3. Run a single domain crate's tests
cargo test -p fsci-stats --lib

# 4. Run the conformance harness (will skip oracle lanes if SciPy missing)
cargo test -p fsci-conformance -- --nocapture

# 5. Run benchmarks for a specific crate
cargo bench -p fsci-linalg
cargo bench -p fsci-fft

# 6. Launch the interactive conformance dashboard
cargo run -p fsci-conformance --bin conformance_dashboard -- \
    --artifact-root crates/fsci-conformance/fixtures/artifacts
```

---

## Crate Reference

Detailed feature lists for each crate live in [`docs/planning/FEATURE_PARITY.md`](docs/planning/FEATURE_PARITY.md) and the per-crate `src/lib.rs` doc comments. The table below summarizes status against the V1 scope contract.

The coverage columns come from `scripts/symbol_census.py` against `scipy 1.17.1`
([`PARITY-COVERAGE.md`](docs/planning/PARITY-COVERAGE.md) and [`symbol_census.json`](docs/planning/symbol_census.json)):
`Declared` counts same-named public Rust declarations, `Real` counts non-placeholder implementations (including differently-named APIs in `census_dispositions.toml`), and `Compared` counts symbols referenced in a `diff_*.rs` live-SciPy differential test.

| Crate | Status | Applicable (`declared / real / compared`) | `diff_*` files | Notes |
|---|---|---|---|---|
| `fsci-linalg` | `parity_green` | 103 (`103 / 103 / 78`) | 40 | `scipy.linalg` + `linalg.interpolative`; CASP audit surface on the solve family |
| `fsci-integrate` | `parity_green` | 32 (`31 / 32 / 14`) | 19 | IVP (incl. Radau IIA & LSODA) / BVP / QUADPACK quadrature |
| `fsci-interpolate` | `parity_green` | 56 (`56 / 56 / 14`) | 14 | Splines, scattered data, RBF with SciPy's polynomial tail |
| `fsci-signal` | `parity_green` | 182 (`175 / 182 / 86`) | 81 | `scipy.signal` + `signal.windows`; IIR/FIR + SOS + spectral + wavelets |
| `fsci-stats` | `parity_green` | 358 (`346 / 353 / 256`) | 256 | `scipy.stats` + `contingency` + `mstats` + `qmc` + `sampling` (`CensoredData` & `Covariance` implemented; `make_distribution` & 4 UNU.RAN classes missing) |
| `fsci-spatial` | `parity_green` | 49 (`48 / 49 / 30`) | 17 | `scipy.spatial` + `distance` + `transform`; KDTree, pdist/cdist, 2-D hulls/Delaunay/Voronoi |
| `fsci-special` | `parity_green` | 358 (`357 / 358 / 208`) | 117 | Gamma, Bessel, Carlson, hypergeometric, orthogonal polynomials |
| `fsci-fft` | `parity_green` | 47 (`47 / 47 / 30`) | 23 | `scipy.fft` + `fftpack`; 1-D/n-D transforms + DCT/DST + Hilbert + FHT |
| `fsci-sparse` | `parity_green` | 114 (`108 / 112 / 77`) | 46 | `scipy.sparse` + `csgraph` + `linalg`; formats + direct + iterative + restarted `eigsh`/`eigs` + graph |
| `fsci-opt` | `parity_green` | 77 (`75 / 77 / 33`) | 47 | `scipy.optimize` + `elementwise` + `differentiate` (incl. `direct`, `trust-krylov`, `trust-constr`, `cobyla`) |
| `fsci-cluster` | `parity_green` | 35 (`35 / 35 / 12`) | 13 | `scipy.cluster.vq` + `hierarchy`; KMeans + DBSCAN + hierarchical + indices |
| `fsci-ndimage` | `parity_green` | 75 (`75 / 75 / 39`) | 34 | Filters, morphology, measurement, geometric transforms |
| `fsci-io` | `parity_green` | 31 (`17 / 24 / 7`) | 1 | `scipy.io` + `arff` + `matlab` + `wavfile`; MATLAB v4/v5 (incl. compressed v7), MM, WAV, NetCDF, IDL, Fortran, HB |
| `fsci-constants` | `parity_green` | 7 (`7 / 7 / 5`) | 5 | CODATA 2022 + SI + math constants |
| `fsci-odr` | `parity_green` | 10 (`10 / 10 / 2`) | 1 | Explicit + implicit + weighted ODR |
| `fsci-datasets` | `parity_green` | 5 (`5 / 5 / 0`) | 0 | Synthetic stand-ins with SciPy's shapes, not SciPy's data |
| `fsci-runtime` | `parity_green` | n/a (FrankenSciPy-native) | 8 | CASP engine + `PolicyController` + `EProcessMonitor` + audit ledger |
| `fsci-arrayapi` | `reference` | n/a | 5 | Reference backend and broadcasting spec used by conformance suite |
| `fsci-conformance` | `parity_green` | n/a (harness) | — | 848<!-- fact:conf_test_files --> integration test files (782<!-- fact:diff_files --> `diff_*`), 18<!-- fact:fsci_packets --> packets, 16<!-- fact:oracle_scripts --> oracle scripts |

---

## Configuration

### Workspace structure

```text
frankenscipy/
├── Cargo.toml                   # Workspace root, 19 members
├── rust-toolchain.toml          # Pinned to nightly
├── crates/
│   ├── fsci-arrayapi/           # Array API backend
│   ├── fsci-cluster/            # KMeans, DBSCAN, hierarchical
│   ├── fsci-conformance/        # Differential harness + dashboard binary
│   ├── fsci-constants/          # CODATA + SI + math
│   ├── fsci-datasets/           # Embedded sample data
│   ├── fsci-fft/                # FFT / DCT / DST / Hilbert / FHT
│   ├── fsci-integrate/          # ODE + quadrature
│   ├── fsci-interpolate/        # Splines + scattered data
│   ├── fsci-io/                 # MATLAB / Matrix Market / WAV / NetCDF / IDL
│   ├── fsci-linalg/             # Dense + structured linear algebra
│   ├── fsci-ndimage/            # Filters + morphology + transforms
│   ├── fsci-odr/                # Orthogonal distance regression
│   ├── fsci-opt/                # Optimizers + root finders + LP/MILP
│   ├── fsci-runtime/            # CASP engine
│   ├── fsci-signal/             # Filter design + spectral + wavelets
│   ├── fsci-sparse/             # Sparse formats + iterative + graph
│   ├── fsci-spatial/            # KDTree + distances + 2-D hulls / Delaunay / Voronoi
│   ├── fsci-special/            # Gamma + Bessel + Carlson + orthopoly + …
│   └── fsci-stats/              # Distributions + tests + regression + QMC
├── docs/                        # ARTIFACT_TOPOLOGY.md, ORACLE_WORKFLOW.md, schemas/, planning/
├── legacy_scipy_code/scipy/     # optional local SciPy source checkout (gitignored; see FAQ)
├── reference/                   # Reference materials
├── fuzz/                        # Fuzz targets (excluded from main workspace)
├── .beads/                      # Issue tracker (br / bv)
└── .github/workflows/           # CI gates G0–G9, nightly fuzz
```

### Key dependencies

| Crate | Purpose |
|---|---|
| [`asupersync`](https://github.com/Dicklesworthstone/asupersync) | RaptorQ systematic encoding and decode recovery verification |
| [`ftui`](https://github.com/Dicklesworthstone/ftui) | Terminal UI rendering for the conformance dashboard |
| `blake3` | Cryptographic hashing for artifact integrity and audit fingerprints |
| `serde` + `serde_json` | Serialization for artifacts and audit events |
| `thiserror` | Ergonomic error derivation |
| `proptest` | Property-based testing |
| `criterion` | Benchmarking (`fsci-linalg`, `fsci-sparse`, `fsci-fft`, `fsci-opt`, `fsci-integrate`, `fsci-special`, `fsci-runtime`, `fsci-arrayapi`) |
| `rand` | RNGs for stochastic tests |
| `toml` | Quality-gate config |

---

## Performance and Quality Gates

The CI pipeline (`.github/workflows/ci.yml`, restructured 2026-09-03 under
`frankenscipy-liel6`) runs **G0 and G1 on every push** to `main`; the full fan-out
(G2–G9, about 40 jobs) runs on the nightly schedule and on `workflow_dispatch`,
because the hosted-runner queue cannot absorb it per push. Every job restores one
shared dependency cache and installs `nightly-2026-08-31`, the channel in
`rust-toolchain.toml` (G1 fails if the two drift apart). The pinned live-SciPy incumbent (scipy 1.17.1 with
numpy 2.4.3, the pair recorded in `fsci_runtime::scipy_incumbent`) is
installed for the oracle lanes and **required**: a test that cannot reach it
fails instead of skipping, and a control job proves that by running one lane
without SciPy and asserting it fails.

| Gate | Job name | Check |
|---|---|---|
| G0 | `G0: integrity fast lane` (push) | Every tracked RaptorQ sidecar matches its source's BLAKE3; `readme_facts.py --check`; every `diff_*.rs` falls in exactly one G3 shard; `cargo test -p fsci-runtime` (byte-exact audit-ledger golden); the G9 tolerance ratchet |
| G1 | `fmt + clippy` (push) | Toolchain pin check, `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` |
| G2 | `unit + property tests (<crate>)` | One job per crate: `cargo test -p <crate>` for the 18 domain crates plus the conformance library |
| G3 | `live-SciPy diff (<shard>)` | The 782<!-- fact:diff_files --> `diff_*` files in 15 shards, each binary built and run with `FSCI_REQUIRE_SCIPY_ORACLE=1` against the pinned SciPy |
| G3 control | `no SciPy must fail` | Runs one oracle-required lane with an interpreter that cannot import SciPy; the job passes only if that lane fails |
| G3b | `live SciPy oracle capture` | `live_oracle_capture` in required-oracle mode against the pinned versions; uploads the capture, its RaptorQ sidecar and decode proof |
| G3c | `goldens + metamorphic + fallback capture` | Golden journeys, the metamorphic suites, the oracle/live/fuzz regression files, and `live_oracle_capture --allow-missing-oracle` |
| G4 | `adversarial smoke` | The conformance `smoke` suite: NaN/Inf propagation and malformed inputs |
| G5 | `E2E scenarios` | Every `e2e_*` integration test |
| G6 | `perf smoke + baseline validation` | Every `perf_*` integration test, `benchmark_gate --check-spec` against the spec §17 budgets, and `raptorq_sidecar --verify` on the published baselines. There is no criterion regression compare in CI: hosted runners are not a stable timing host |
| G7 | `schema + evidence packs` | `schema_validation` plus every `evidence_p2c*` pack |
| G8 | `RaptorQ proofs` | `raptorq_proofs`: decode-proof verification for the committed sidecars |
| G9 | `tolerance-policy ratchet` | `tolerance_lint --max-violations 169` over the `FSCI-P2C-*.json` fixtures (threshold may only fall) plus the harness ratchet: every `tests/diff_*.rs` tolerance contract (`const *_TOL: f64` and bare `<= <literal>` comparisons) is checked against the committed `fixtures/tolerance_baseline.json` — a loosened value, an unanchored contract, or a stale baseline entry fails the build, and `--write-baseline` refuses to adopt loosened values (frankenscipy-6a5s9). A tolerance passed as a literal argument to a comparison helper is not a contract the ratchet can see; the harnesses that still do this are listed in `frankenscipy-el4n5` |

A separate `fuzz_nightly.yml` workflow runs nine `fsci-special` fuzz targets
under ASan on a nightly schedule (an earlier `address,undefined` sanitizer
flag was rejected by rustc at compile time and kept the workflow red before
any target fuzzed; fixed 2026-09-04).

The first fully green full-fan-out CI run completed on 2026-09-08: workflow run [`34180840286`](https://github.com/Dicklesworthstone/frankenscipy/actions/runs/34180840286) passed all 43 jobs across G1–G9 with zero failures. That is not a standing guarantee: of the 16 scheduled fan-outs after it, 7 were green and the runs of 2026-09-22 and 2026-09-23 were red. The next fully green fan-out was the scheduled run [`36123052714`](https://github.com/Dicklesworthstone/frankenscipy/actions/runs/36123052714) on 2026-09-25: 45 of 45 jobs, including the no-SciPy control.

### Benchmarks

Each compute-heavy crate ships a `criterion` benchmark harness. Run a single crate's bench:

```bash
cargo bench -p fsci-linalg          # decompositions and solvers
cargo bench -p fsci-fft              # forward and inverse transforms
cargo bench -p fsci-sparse           # iterative solvers and graph algos
cargo bench -p fsci-opt              # minimizer convergence
cargo bench -p fsci-integrate        # IVP and quadrature
cargo bench -p fsci-special          # gamma / Bessel / hypergeometric
cargo bench -p fsci-runtime          # CASP selection overhead
```

The mandatory optimization loop is:

1. **Baseline.** Record `p50` / `p95` / `p99` and memory.
2. **Profile.** Identify real hotspots, not guessed ones.
3. **Implement one optimization lever.**
4. **Prove behavior unchanged** via conformance + invariant checks.
5. **Re-baseline and emit delta artifact.**

---

## Troubleshooting

### `error: the option Z is only accepted on the nightly compiler`

You are on stable. FrankenSciPy is pinned to nightly by `rust-toolchain.toml`. Run:

```bash
rustup toolchain install nightly
rustup component add rustfmt clippy --toolchain nightly
```

Cargo will then read the toolchain file automatically when invoked inside the repo.

### `PythonSciPyMissing` in conformance output

The strict oracle lane requires SciPy on `PATH`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install "scipy>=1.13" "numpy>=2.0"
cargo test -p fsci-conformance -- --nocapture
# Then re-run the live-SciPy lane explicitly:
cargo run -p fsci-conformance --bin live_oracle_capture -- --output target/oracle.json
```

The pure-Rust self-check lane never needs SciPy and runs unconditionally.

### A test hangs on `cargo test --workspace`

If a single test reports `has been running for over 60 seconds`, that named test usually pinpoints a deadlock. The three known-and-fixed structural cases are:

1. `fsci-integrate adaptive_gk15` looping on non-finite integrand values.
2. `fsci-sparse lgmres_inner` spinning on an identity-like operator at `k=0` lucky breakdown.
3. `fsci-fft` shared plan cache racing between `plan.rs` and `transforms.rs` test modules.

All three are now guarded, but if you hit a new case file a beads issue and check whether the offending kernel needs a NaN/Inf short-circuit or a test-lock around shared mutable state.

### Tokio refuses to resolve / `hyper` shows up in `cargo tree`

Something pulled in a tokio-flavored dependency by accident. Run:

```bash
cargo tree -i tokio
```

…and remove the offending crate. The FrankenSciPy workspace forbids `tokio`, `hyper`, `reqwest`, `axum`, `tower` (tokio adapter), `async-std`, `smol`, or anything that transitively depends on them. Use `asupersync` equivalents instead.

### Builds are slow / OOM during `cargo build`

`fsci-stats` (~144K<!-- fact:src_lines_fsci_stats --> source lines including inline tests) and `fsci-special` (~85K<!-- fact:src_lines_fsci_special -->) are the largest compilation units. Building them in parallel can exhaust RAM on smaller hosts. Use:

```bash
CARGO_BUILD_JOBS=2 cargo build --workspace --release
```

The release profile uses `codegen-units = 1` and `lto = true`; debug builds are much cheaper if you only need to iterate.

### Conformance writes are mismatched after a parallel test run

The `fsci-conformance` writer for `parity_report.{json,raptorq.json,decode_proof.json}` is serialized via a process-global mutex. If you see mismatched sidecars, you are likely running an older binary that predates [frankenscipy-prngc](https://github.com/Dicklesworthstone/frankenscipy/commits/main). Rebuild.

---

## Limitations

FrankenSciPy is pre-1.0. The following are intentional and tracked:

- **Tagged release available.** The workspace is released at `0.5.2` across all crates on crates.io with strict `#![forbid(unsafe_code)]` enforcement.
- **Name coverage vs behavioural parity.** Across 33<!-- fact:census_modules --> `scipy.*` modules (`1,555`<!-- fact:census_scipy --> public symbols; `17`<!-- fact:census_na --> N/A; `1,538`<!-- fact:census_applicable --> applicable), `scripts/symbol_census.py` counts **`1,498`<!-- fact:census_declared --> declared (`97.4%`)**, **`1,531`<!-- fact:census_real --> real (`99.5%`)**, and **`904`<!-- fact:census_compared --> differentially compared (`58.8%`)** (see [`docs/planning/PARITY-COVERAGE.md`](docs/planning/PARITY-COVERAGE.md) and [`docs/planning/symbol_census.json`](docs/planning/symbol_census.json)). The 7 missing symbols are recorded in `docs/planning/census_dispositions.toml`. The earlier 1,300-symbol census listed `optimize.direct`, `stats.CensoredData` and `stats.Covariance` as residual focus areas; they are implemented and are not in that missing list.
- **No GPU or distributed backends.** All kernels are single-process CPU.
- **No FFI to BLAS / LAPACK.** All linear algebra is implemented in safe Rust; we lose hand-tuned-vendor-kernel performance for the largest matrices in exchange for memory safety and embeddability. Profile-first optimization closes this gap routine by routine.
- **Heavy-tail distribution moments return `NaN`.** For families like `Alpha`, `Cauchy` (mean), `HalfCauchy` (mean/var), and some `Pareto` parameter regimes, the relevant moment integral diverges. We return `NaN` and document it rather than silently returning truncated finite numbers.
- **Resolved numerical defects from the historical backlog:**
  - `frankenscipy-5lz5e` — `goodness_of_fit` fits the normal with `ddof=1`, agreeing with SciPy's sample-scale contract (closed).
  - `frankenscipy-2sjwo` — SVD bounding recipe uses consistent decomposition epsilon (closed).
  - `frankenscipy-jyfke` — `sos2zpk` zero trimming aligns with SciPy (closed).
  - `frankenscipy-drb0i` — CZT degenerate parameter handling aligned (closed).
  - `frankenscipy-0xy3l`, `frankenscipy-6d400` — test load stability resolved (closed).

Workstreams are tracked in [`.beads/beads.jsonl`](.beads/beads.jsonl) and surfaced through `br ready` and `bv --robot-triage`.

---

## FAQ

**Q. Why not just call SciPy from Rust via PyO3?**
A. Because then you still have the GIL, the Python object model, the SciPy install footprint, the Python build dependency chain, and zero ability to reason about memory safety or runtime algorithm selection. The whole point is to remove Python from the hot path.

**Q. Why not use `ndarray` + `nalgebra` + `argmin` + `linfa` + a hand-rolled wrapper?**
A. You can. That stack gives you fast linear algebra and a couple of solvers. It does not give you SciPy parity, a conformance harness against the real SciPy, an audited runtime algorithm selector, a distribution moment surface for 100+ distributions, RaptorQ-backed artifact durability, or 848<!-- fact:conf_test_files --> conformance test files covering the same surface. FrankenSciPy is the integration of all of that into one Cargo workspace.

**Q. Why no tokio?**
A. FrankenSciPy is a synchronous numerical library; none of its public API is async, and dragging in tokio's heavyweight ecosystem (`hyper`, `reqwest`, `axum`, `tower`, lots of transitive features) is forbidden. `asupersync` is consumed exclusively for RaptorQ systematic encoding and decode recovery verification in `fsci-conformance`.

**Q. What is CASP, in one sentence?**
A. A runtime algorithm selector that picks between concrete solvers by minimizing expected loss over a calibrated decision matrix, conditioned on evidence about your specific problem instance (conditioning, structure, sparsity, prior backward error), and emits an audit ledger entry every time it does so.

**Q. Is this faster than SciPy?**
A. For individual kernels, mileage varies by problem size, conditioning, and structure. The honest answer: this is a profile-first, proof-backed project. Benchmarks live in each crate's `benches/` directory under `criterion`, and the optimization loop requires a delta artifact for every change. Performance work focuses on tail latency (`p95` / `p99`), memory budget, and convergence cost, and is gated against the conformance harness so a speedup can never weaken a tolerance contract.

**Q. Can I use this from Python?**
A. Yes, via the optional, separately packaged Python adapter in [`bindings/python/`](bindings/python/README.md) (`frankenscipy` wheel built with `maturin` and PyO3). It is excluded from the root Cargo workspace so pure-Rust consumers never require Python headers, `pyo3`, or a Python runtime. It covers a measured qualified subset of **34 operations** across `linalg` (12), `optimize` (5), and `stats` (17) — tracked separately from the 19-crate Rust symbol census — reuses core `RuntimeMode` / CASP decisions and warnings, fails closed with `UnsupportedFeatureError` on anything outside the subset, and never imports or delegates to SciPy.

**Q. What does `#![forbid(unsafe_code)]` workspace-wide cost me?**
A. The freedom to write `unsafe { std::mem::transmute(…) }`. In practice, idiomatic Rust covers the entire surface FrankenSciPy targets; no hot path has yet needed unsafe. If one ever does, the bar is "isolated behind an audited interface with property tests and a recorded threat-model note."

**Q. What does "strict vs hardened mode" mean operationally?**
A. The `SolverPortfolio` is constructed in one of two modes. **Strict** matches SciPy observable behavior on the V1 scope and refuses to repair malformed input (fail-closed). **Hardened** preserves the API contract but adds guards: a dimension cap, non-finite checks that cannot be switched off, and rejection of matrices with `rcond < 1e-14` in `fsci-linalg`. It rejects rather than repairs. Pick Strict for migration parity testing; pick Hardened where a typed rejection is preferable to a result computed from dubious input.

**Q. Where is the SciPy oracle?**
A. The behavioral oracle is an installed SciPy, not a source tree: the pinned pair SciPy 1.17.1 / NumPy 2.4.3, resolved through `fsci_runtime::scipy_incumbent` (CI installs exactly that pair). The diff tests and the Python oracle scripts under `crates/fsci-conformance/python_oracle/` import `scipy.*` from it. `legacy_scipy_code/scipy/` is a gitignored placeholder for reading SciPy's source locally; populate it with `git clone --depth 1 --branch v1.17.1 https://github.com/scipy/scipy legacy_scipy_code/scipy` if you want the source next to the port.

**Q. How do I file a bug?**
A. GitHub issues are open. Bug reports, especially numerical-regression reports with a minimal reproducer and the relevant tolerance, are the most useful contribution. See *About Contributions* below for context on PRs.

---

## Documentation Map

| Document | Purpose |
|---|---|
| [`README.md`](README.md) | You are here |
| [`CHANGELOG.md`](CHANGELOG.md) | Landed capabilities, by domain, with linked commits |
| [`AGENTS.md`](AGENTS.md) | Guidelines and conventions for AI agents working in the repo |
| [`docs/planning/COMPREHENSIVE_SPEC_FOR_FRANKENSCIPY_V1.md`](docs/planning/COMPREHENSIVE_SPEC_FOR_FRANKENSCIPY_V1.md) | Prime directive, product thesis, V1 scope, compatibility/security model |
| [`docs/planning/FEATURE_PARITY.md`](docs/planning/FEATURE_PARITY.md) | Per-module SciPy parity assessment |
| [`docs/planning/PROPOSED_ARCHITECTURE.md`](docs/planning/PROPOSED_ARCHITECTURE.md) | Crate map, runtime plan, mode model, performance contract |
| [`docs/planning/PLAN_TO_PORT_SCIPY_TO_RUST.md`](docs/planning/PLAN_TO_PORT_SCIPY_TO_RUST.md) | Porting strategy and prioritization |
| [`docs/planning/EXISTING_SCIPY_STRUCTURE.md`](docs/planning/EXISTING_SCIPY_STRUCTURE.md) | Reference catalog of the SciPy public surface |
| [`docs/planning/EXHAUSTIVE_LEGACY_ANALYSIS.md`](docs/planning/EXHAUSTIVE_LEGACY_ANALYSIS.md) | Deep audit of the legacy SciPy code paths the conformance harness targets |
| [`docs/ARTIFACT_TOPOLOGY.md`](docs/) | Locked artifact directory schema |
| [`docs/ORACLE_WORKFLOW.md`](docs/) | Full Python oracle capture → regen → provenance → CI lane workflow |
| [`docs/schemas/`](docs/) | Governance-gated JSON schemas (`behavior_ledger`, `contract_table`, `threat_matrix`) |
| [`docs/planning/SPEC_CROSSWALK_FRANKENSQLITE_TO_FRANKENSCIPY.md`](docs/planning/SPEC_CROSSWALK_FRANKENSQLITE_TO_FRANKENSCIPY.md) | Cross-project doctrine alignment with the FrankenSQLite project |

---

## About Contributions

*About Contributions:* Please don't take this the wrong way, but I do not accept outside contributions for any of my projects. I simply don't have the mental bandwidth to review anything, and it's my name on the thing, so I'm responsible for any problems it causes; thus, the risk-reward is highly asymmetric from my perspective. I'd also have to worry about other "stakeholders," which seems unwise for tools I mostly make for myself for free. Feel free to submit issues, and even PRs if you want to illustrate a proposed fix, but know I won't merge them directly. Instead, I'll have Claude or Codex review submissions via `gh` and independently decide whether and how to address them. Bug reports in particular are welcome. Sorry if this offends, but I want to avoid wasted time and hurt feelings. I understand this isn't in sync with the prevailing open-source ethos that seeks community contributions, but it's the only way I can move at this velocity and keep my sanity.

---

## License

MIT with an OpenAI/Anthropic Rider. See [`LICENSE`](LICENSE) for the full text.
