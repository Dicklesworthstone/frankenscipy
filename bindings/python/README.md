# `frankenscipy` — Optional Python Adapter

Separately packaged PyO3/Maturin wheel exposing a **measured, qualified subset** of FrankenSciPy's safe Rust kernels (`fsci-linalg`, `fsci-opt`, `fsci-stats`, `fsci-runtime`) to Python compatibility-zone workloads.

## Workspace Isolation

`bindings/python` is explicitly excluded from the root Rust workspace (`Cargo.toml` `[workspace] exclude`) and maintains its own standalone `[workspace]` table and `Cargo.lock`. Building or testing the 19-crate pure-Rust FrankenSciPy workspace never pulls in `pyo3`, `numpy`, Python headers, or a Python runtime.

## Qualified Python Denominator (Separate from Rust API Coverage)

The Python adapter denominator is deliberately scoped and reported independently of the pure-Rust workspace symbol census (`docs/planning/symbol_census.json`):

| Domain | Qualified Count | Operations | Rust Backing |
|---|---:|---|---|
| `frankenscipy.linalg` | 12 | `solve`, `solve_with_certificate`, `solve_triangular`, `inv`, `det`, `lstsq`, `pinv`, `lu`, `qr`, `svd`, `cholesky`, `eigh` | `fsci-linalg`, `fsci-runtime` |
| `frankenscipy.optimize` | 5 | `minimize`, `select_method`, `root_scalar`, `brentq`, `linprog` | `fsci-opt`, `fsci-runtime` |
| `frankenscipy.stats` | 17 | `norm`, `t`, `chi2`, `f`, `beta`, `gamma`, `expon`, `poisson`, `binom`, `Covariance`, `multivariate_normal`, `ttest_ind`, `ttest_1samp`, `pearsonr`, `spearmanr`, `describe`, `ks_1samp` | `fsci-stats`, `fsci-runtime` |
| **Total qualified Python subset** | **34** | Queryable at runtime via `frankenscipy.coverage_manifest()` | 4 core Rust crates |

## Non-Delegation Guarantee

- `scipy` is **not** a build or runtime dependency of `frankenscipy` (only `numpy>=1.26` is required).
- `frankenscipy` never imports or falls back to `scipy`.
- Any operation, method, dtype, or keyword option outside the qualified subset raises `UnsupportedFeatureError` (a subclass of both `FrankenSciPyError` and `NotImplementedError`).

## Array, Stride, Mutation, Dtype, Exception, and Warning Semantics

Inspectable programmatically via `frankenscipy.array_policy()`:

- **Strides & Memory Layouts:** C-contiguous, Fortran-contiguous (`order='F'`), transposed (`.T`), sliced (`[::2, ::3]`), negative-stride (`[::-1]`), and broadcast NumPy views are read in logical row-major C-order. All array outputs are freshly allocated C-contiguous `float64` NumPy arrays.
- **Mutation Safety:** Caller buffers are never mutated, including read-only arrays (`arr.flags.writeable = False`). Passing `overwrite_a=True` or `overwrite_b=True` fails closed with `UnsupportedFeatureError`.
- **Dtype Policy:**
  - `float64`: read directly without mutating or copying the Python buffer.
  - `float32`, `float16`, signed/unsigned integers (`int8..64`, `uint8..64`), `bool`: promoted on a fresh `float64` copy using IEEE-754 NumPy conversion; outputs are `float64`.
  - `complex64` / `complex128`: fail closed with `UnsupportedFeatureError` (qualified subset is real-valued).
  - Non-numeric dtypes (`object`, `str`, `bytes`, `datetime64`, `timedelta64`, structured `void`): fail closed with `TypeError`.
- **Runtime Modes & Core Decisions:**
  - `mode="strict"` (default) and `mode="hardened"` map directly to `fsci_runtime::RuntimeMode`.
  - Linear solves reuse `fsci-linalg`'s CASP solver portfolio (`solve_with_certificate` exposes the `SolveCertificate` decision record); `mode="hardened"` rejects severely ill-conditioned matrices (`rcond < 1e-14`) with `LinAlgError`.
  - `optimize.minimize(..., method=None)` reuses `fsci-opt`'s CASP `select_minimize_method` decision (`optimize.select_method` exposes it directly); `mode="hardened"` rejects unknown solver options with `UnsupportedFeatureError`.
  - `stats` hypothesis tests reuse `fsci-stats` `StatsOptions` (`mode="hardened"` rejects non-finite samples).
- **Warnings & Exceptions:**
  - Core `fsci_runtime::warn` diagnostics (`ConstantInputWarning`, `NearConstantInputWarning`, `DegenerateDataWarning`, `OptimizeWarning`) and `fsci_linalg::LinalgWarning::IllConditioned` (`LinAlgWarning`) are emitted through Python's standard `warnings.warn` mechanism.
  - Singular / non-positive-definite / hardened-rcond rejections raise `LinAlgError`; shape/domain/finiteness errors raise `ValueError`; unsupported features raise `UnsupportedFeatureError`.

## Building the Wheel

```bash
# Build a release wheel (requires maturin and Python headers for the target interpreter):
maturin build --release --manifest-path bindings/python/Cargo.toml --out dist/

# Install into a clean venv without SciPy:
python3 -m venv .venv-fsci
.venv-fsci/bin/pip install numpy pytest
.venv-fsci/bin/pip install --no-deps dist/frankenscipy-*.whl
```

## Running the Acceptance Suite Against a Separate SciPy Oracle

The acceptance tests actively block in-process `scipy` imports via `sys.meta_path` and run a separate subprocess oracle against a pinned SciPy environment (`FSCI_SCIPY_ORACLE_PYTHON`):

```bash
FSCI_SCIPY_ORACLE_PYTHON=/path/to/pinned-scipy-venv/bin/python \
  .venv-fsci/bin/pytest -v bindings/python/tests
```
